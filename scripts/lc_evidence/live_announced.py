"""Evaluate the production information in dated LC plan bulletins, without treating them as orders."""
import argparse
from calendar import monthrange
from itertools import product
from pathlib import Path
import numpy as np

from . import live_replay as replay,live_plan as plan,live_curve as curve
from .record import (ROOT,VERIFY,read,rows,require,check_hashes,fingerprints,finish,private_directory,
                     write_json,months)

DOC = ROOT/'references/lc_evidence_live_announced_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*replay.FILES,replay.OUT,*plan.FILES,plan.OUT,*curve.FILES,curve.OUT,
                           DOC,Path(__file__).resolve()]))
SET = list(product(P['proxies'],P['modes'],P['scale']))
CENTER = ('total','parent',.05)
COMPARE = ('total','concurrent',.05)
N = replay.N


def books(study,version):
    root = study/'实据校核_20261225'
    def table(d,f,module):
        record = read(module.OUT)
        check_hashes(record,module.FILES)
        return rows(root/(d+version)/f,record['local_sha256'][f])
    dates = months('2024-07','2026-06')
    p = [r for r in table('排产','issues.csv',plan) if r['target'] in dates]
    a = [r for r in table('曲线','strip.csv',curve) if r['month'] in dates and r['rank']=='10']
    require([r['month'] for r in a]==[r['target'] for r in p]==dates,'History')
    same = np.array([r['forecast'][:10]==b['day'] for r,b in zip(p[1:],a[1:])])
    early = np.array([r['forecast'][:10]<b['day'] for r,b in zip(p[1:],a[1:])])
    clean = np.array([not r['flags'] for r in p[1:]])
    month = np.array([r['forecast'][:7]<r['target'] for r in p[1:]])
    require(np.all(early|same) and np.flatnonzero(same).tolist()==[8] and
            all(r['forecast']<r['release'] for r in p),'Announcement order')
    prior = np.arange(len(early))<14
    before = dict(full=np.ones(len(early),dtype=bool),early=early,
                  initial=early&prior,extension=early&~prior,clean=early&clean)
    def values(items,key):
        return np.log([float(r[key]) for r in items])
    total = (values(p,'planned')-values(p,'prior'))[1:]
    calendar = np.diff(np.log([monthrange(*map(int,x.split('-')))[1] for x in dates]))
    shifts = dict(total=total,daily=total-calendar,changes=np.diff(values(p,'planned')))
    targets = {}
    for s,q in product(('spot','wind'),('close','settle')):
        y = np.column_stack([np.diff(values(a,s)-values(a,'cpi')),np.diff(values(a,'q')),
                             np.diff(values(a,'mysteel')),(values(a,q+'1')-values(a,s))[1:]])
        targets[s,q] = y
    return targets,shifts,calendar,before,int(month[early].sum())


def signal(y,mode):
    logq = y[:,1]
    if mode=='concurrent':
        return logq
    require(mode=='parent' and len(logq)==N,'Futures information state')
    return np.repeat(np.log(np.exp(logq).reshape(-1,8).mean(1)),8)


def weights(news,x,width):
    a = (news[:,None]-x)**2
    z = np.exp((a.min(1)[:,None]-a)*(.5/width**2))
    z /= z.sum(1)[:,None]
    require(z.min()>0 and np.isfinite(z).all(),'All histories')
    return z


def loss(x,p):
    # Normalize by zero-growth / zero-basis error separately within the reporting window.
    scale = (x*x).sum(0)
    require(min(scale)>0,'Nondegenerate reporting window')
    by = ((x-p)**2).sum(0)/scale
    return np.sqrt(np.r_[by.mean(),by[[0,2,3]].mean(),by])


def summary(x,p,benchmark):
    vals = loss(x,p)
    old = loss(x,benchmark)
    return dict(joint=vals[0],other=vals[1],improvement=old[0]-vals[0],external=old[1]-vals[1],
                spot_err=vals[2],q_err=vals[3],i_err=vals[4],basis_err=vals[5],q_gain=old[3]-vals[3],
                q_hits=int(np.sum(p[:,1]*x[:,1]>0)))


def combine(panel,projected):
    d = replay.windows(panel,'material_622')
    cost = read(replay.tree.sc.cost.OUT)['settings']['composite']['sigma']
    demand = replay.news.filtered()['material_622']
    u,c = replay.deviations(projected,d,(demand,cost),2)
    return {r:replay.kernel(u,c,r,1.) for r in replay.P['roles']}


def run(study,version,dest):
    private_directory(dest)
    parent = replay.validate(read(replay.OUT))
    panel = replay.data.panel(study)
    market,signals,cal,windows,advance = books(study,version)
    both = {key:replay.observed(panel,*key) for key in market}
    for key,y in market.items():
        np.testing.assert_allclose(y[:14,[0,1,3]],both[key][:,[0,1,3]],atol=1e-11,rtol=0)
    counts = {key:int(mask.sum()) for key,mask in windows.items()}
    early = windows['early']
    control = market['spot','close'][early,1]
    direct = signals['total'][early]
    mechanical = dict(sign=int(np.sum(direct*control>0)),ratio=float(np.linalg.norm(direct)/
                  np.linalg.norm(control)),loss=float(np.linalg.norm(direct-control)/np.linalg.norm(control)))
    records,main,extra,dated = [],[],[],[]
    for index,case in enumerate(replay.TRIALS):
        sample,report = replay.evidence(study,version,case)
        require(report['passed'] and report['solution']==parent['trials'][index]['solution'],'Matching tree')
        y,zero,projected = sample
        post = combine(panel,projected)
        predictions = {a:w@y for a,w in post.items()}
        base = np.broadcast_to(y.mean(0),(23,4))
        for role,pred in predictions.items():
            check = replay.metrics(both['spot','close'],pred)
            require(abs(check['joint']-parent['trials'][index]['central'][role]['joint'])<1.e-11,
                    'Original conditioning')
        kept = []
        for choice in SET:
            kind,mode,width = choice
            signal_now = signal(y,mode)
            probability = weights(signals[kind],signal_now,width)
            forecast = probability@y
            if mode=='parent':
                constant = probability.reshape(23,-1,8)
                require(abs(np.ptp(constant,axis=2)).max()<1e-13,'No knowledge of next shock')
            descr = dict(tree=index,mapping=kind,mode=mode,width=width)
            for (s,q),x in market.items():
                actual = x.copy()
                if kind=='daily':
                    actual[:,1] -= cal
                for tag,mask in windows.items():
                    rec = summary(actual[mask],forecast[mask],base[mask])
                    main.append(dict(**descr,spot=s,quote=q,sample=tag,**rec))
                    if tag=='early' and (s,q)==('spot','close'):
                        kept.append(dict(**descr,**rec))
            if choice not in (CENTER,COMPARE):
                continue
            for j,row in enumerate(forecast):
                dated.append(dict(**descr,month=months('2024-08','2026-06')[j],eligible=int(early[j]),
                                  **dict(zip(replay.KEYS,row,strict=True))))
            for role,p0 in post.items():
                joint = probability[:14]*p0
                joint /= joint.sum(1)[:,None]
                require(joint.min()>0 and abs(joint.sum(1)-1).max()<1.e-11,'All history reweighting')
                mask = early[:14]
                for (s,q),y0 in both.items():
                    extra.append(dict(**descr,role=role,spot=s,quote=q,
                           **summary(y0[mask],(joint@y)[mask],predictions[role][mask])))
        recent = [a for a in main if a['tree']==index and a['mapping']=='total' and
                  a['width']==.05 and a['spot']=='spot' and a['quote']=='close']
        overlap = [a for a in extra if a['tree']==index and a['spot']=='spot' and a['quote']=='close']
        records.append(dict(case=list(case),tree=index,solution=report['solution'],primary=recent,
            initial=overlap,q_improved=int(sum(a['q_gain']>0 for a in kept)),
            external_improved=int(sum(a['external']>0 for a in kept)),
            both=int(sum(a['q_gain']>0 and a['external']>0 for a in kept))))
        print(index,case,records[-1]['both'],flush=True)
    return finish(dest,dict(sha256_lf=fingerprints(FILES),design=P,counts=counts,prior_month=advance,
                      plan_only=mechanical,cases=records,full=len(main),overlap=len(extra),estimated=False),
                 {'full.csv':main,'overlap.csv':extra,'dates.csv':dated})


def validate(r):
    check_hashes(r,FILES)
    require(r['design']==P and r['counts']['full']==23 and r['counts']['early']==22 and
            r['counts']['initial']==13 and r['counts']['extension']==9 and not r['estimated'],
            'Full and before-date panels')
    require([tuple(x['case']) for x in r['cases']]==replay.TRIALS and r['full']==4320 and
            r['overlap']==384,'Sensitivity comparisons')
    for a in r['cases']:
        require(len(a['primary'])==10 and len(a['initial'])==8 and
                0<=a['both']<=min(a['q_improved'],a['external_improved'])<=18,'Subsamples')
    return r


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--public',action='store_true')
    args = vars(p.parse_args())
    public = args.pop('public')
    result = validate(run(**args))
    if public:
        write_json(OUT,result)
