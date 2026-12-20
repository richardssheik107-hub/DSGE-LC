"""Separate prior plans from production innovations on the same 28 survey months."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh

from . import batch_news as news, schedule_split as empirical
from .record import (VERIFY, check_hashes, close, finish, fingerprints, private_directory,
                     read, require, rows, write_json)

db = empirical.db
FILES = list(dict.fromkeys([*db.FILES,db.OUT,*news.FILES,news.OUT,*empirical.FILES,
                            empirical.OUT,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_plan_innovations_20261220.json'
PLAN = dict(start=35,end=63,months=28,base_month='2020-01',seed=202612200476,paths=32768,
            series=['B9','R26'],window=['2022-12','2025-03'],kernel='four independent signs',
            scope='Ex post comparison, no estimation. Cross-products divided by observed-output '
                  'and price norms. Local expectations are normalized after integrating.')
START, END = PLAN['start'], PLAN['end']


def loading_sets(base):
    diag = db.validate(read(db.OUT))
    b,r = read(db.bg.OUT),read(db.rg.OUT)
    for src, (tag,_,ir) in zip(diag['cases'],db.load(base,b,r),strict=True):
        require(src['tag']==tag,'Coverage')
        yield tag,src['group'],np.asarray(ir)[:,:,[0,1,3]]
    v = news.validate(read(news.OUT))
    path = base/'合同与生产_20261220/分期消息/response.csv'
    for row,case in zip(rows(path,v['local_sha256'][path.name]),v['cases'],strict=True):
        require(int(row['id'])==case['id'] and row['keys'].split()[:5]==['P','Q','C','L','plan'],'Queue')
        g = 'news_supported' if case['support']['minimum']>0 else 'news_crossed'
        yield 'N'+row['id'],g,np.array(json.loads(row['impulse']))[:,[0,1,4]].transpose(0,2,1)


def expose(ir):
    """Shock month s maps to each outcome t. Plan t-1 uses information through t-1."""
    require(ir.shape==(69,4,3) and np.all(np.isfinite(ir)),'Impulses')
    require(np.max(abs(ir[:,3]))<1e-10,'Collateral has first-order effects')
    gap = float(np.max(abs(ir[1:,:,1]-ir[:-1,:,2])))
    require(gap<1e-10,'Announced decision misdated')
    t = np.arange(START,END)
    def at(lag,j):
        k = t[:,None]-lag-np.arange(END)
        return np.where((k>=0)[:,:,None],ir[k,:3,j],0.)
    spot,prev,prev2 = at(0,0),at(1,0),at(2,0)
    q,old,plan = at(0,1),at(1,1),at(1,2)
    surprise = np.zeros_like(q)
    surprise[np.arange(len(t)),t] = ir[0,:3,1]
    require(np.max(abs(q-plan-surprise))<1e-10,'Conditional forecast')
    return (spot-prev,prev-prev2,q-old,plan-old,surprise),gap


def center(x):
    return x-x.mean(axis=0)


def gram(x,y):
    a,b = center(x),center(y)
    v = np.einsum('stj,stk->jk',a,b)
    return (v+v.T)/2


def operator(a,b):
    require(np.linalg.eigvalsh(b).min()>1.e-16,'Degenerate scale')
    return float(abs(eigvalsh(a,b)).max())


def moments(x,q,plan,u):
    p,v = gram(x,x),gram(q,q)
    scale = np.sqrt(p.trace()*v.trace())
    sep = np.sqrt(p.diagonal()*v.diagonal())
    a,b,c = (gram(x,y) for y in (q,plan,u))
    close(float(abs(a-b-c).max()/scale),0,1e-8)
    # If an updated plan absorbs a fixed fraction of the current innovation
    # from each source on each date, the remainder is between 0 and 100%.
    cells = center(x)*u
    pos = np.maximum(cells,0).sum(axis=(0,1))
    neg = np.minimum(cells,0).sum(axis=(0,1))
    require(np.max(abs(pos+neg-c.diagonal()))<1e-12,'Cell accounting')
    eigen = np.sqrt(operator(c,p)*operator(c,v))
    return dict(joint=[float(g.trace()/scale) for g in (a,b,c)],
                by_source=[(g.diagonal()/sep).tolist() for g in (a,b,c)],
                live_interval=[float(neg.sum()/scale),float(pos.sum()/scale)],
                free_independent_upper=float(max(pos/sep)),
                corr_ceiling=float(eigen))


def bound_history(x,q,plan,u,target,tape):
    """One score per simulated history. The same innovations price all decisions."""
    z = []
    for part in np.array_split(tape,32):
        vec = part.reshape(len(part),-1)
        p,y,b,f = [center((vec@a.reshape(len(a),-1).T).T).T for a in (x,q,plan,u)]
        den = np.linalg.norm(p,axis=1)*np.linalg.norm(y,axis=1)
        require(float(den.min())>0,'Nonpositive denominator')
        z.append(np.array([(p*t).sum(axis=1)/den for t in (y,b,f)]).T)
    v = np.vstack(z)
    require(np.max(abs(v[:,0]-v[:,1]-v[:,2]))<1e-8,'History decomposition')
    return dict(n=len(v),median=np.median(v,axis=0).tolist(),at_least=np.sum(v>=target,axis=0).tolist(),
                joint=int(np.sum(np.all(v>=target,axis=1)))),v


def target():
    data = empirical.validate(read(empirical.OUT))['panels']['all']
    values = []
    for key in ('price','lag_price'):
        t = data[key]
        require(t['n']==PLAN['months'],'Observed coverage')
        v = t['scores']
        values.append([t['total'],v['plan'],v['miss']+v['version']])
    return values


def validate(record):
    check_hashes(record,FILES)
    require(record['market']==target() and record['plan']==PLAN,'Window')
    expected = [c['tag'] for c in read(db.OUT)['cases']]+['N'+str(i) for i in range(54)]
    require([r['tag'] for r in record['cases']]==expected,'Omitted case')
    source = read(db.OUT)['cases']
    status = [t['group'] for t in source]+[
        'news_supported' if t['support']['minimum']>0 else 'news_crossed' for t in read(news.OUT)['cases']]
    for group,r in zip(status,record['cases'],strict=True):
        require(r['group']==group and 0<=r['gap']<1e-10,'Wrong branch')
        for k in ('now','lag'):
            t = r[k]
            a,b,c = t['joint']
            close(a,b+c)
            require(max(abs(np.array(t['by_source'])[0]-np.sum(t['by_source'][1:],axis=0)))<1e-8,
                    'Shock components')
            lo,hi = t['live_interval']
            require(lo<=min(c,0)+1e-10 and hi>=max(c,0)-1e-10 and
                    hi<=t['free_independent_upper']+1e-10 and abs(c)<=t['corr_ceiling']+1e-10,
                    'Attenuation or covariance bounds')
    require(list(record['history'])==PLAN['series'],'Histories')
    for outputs in record['history'].values():
        for k in ('now','lag'):
            h = outputs[k]
            require(h['n']==PLAN['paths'] and 0<=h['joint']<=min(h['at_least']) and
                    max(h['at_least'])<=h['n'],'History counts')
    return record


def run(base,out):
    folder = private_directory(out)
    sig = fingerprints(FILES)
    market = target()
    cases,history,table = [],{},[]
    # Same code ordering as the four-shock kernel. The fourth sign is drawn
    # and then omitted from the dot product only after checking its loading.
    ids = np.random.default_rng(PLAN['seed']).integers(16,size=(PLAN['paths'],END),dtype=np.int8)
    eps = np.array([[(1 if (i & j) else -1) for j in (8,4,2,1)] for i in range(16)])
    require(np.array_equal(eps,db.rg.rv.Reserved(**db.rg.SCOPE['chosen']).eps),'Kernel order')
    tape = eps[ids,:3].astype(float)
    for tag,group,ir in loading_sets(base):
        (x,l,q,s,u),gap = expose(ir)
        e = dict(tag=tag,group=group,gap=gap,now=moments(x,q,s,u),lag=moments(l,q,s,u))
        require((l*u==0).all(),'Anticipative price')
        cases.append(e)
        if tag in PLAN['series']:
            hist = {}
            for k,v,m in zip(('now','lag'),(x,l),market,strict=True):
                hist[k],a = bound_history(v,q,s,u,np.array(m),tape)
                table.extend(dict(tag=tag,which=k,path=j,total=t[0],plan=t[1],unexpected=t[2])
                             for j,t in enumerate(a))
            history[tag] = hist
    rec = validate(dict(sha256_lf=sig,plan=PLAN,market=market,cases=cases,history=history))
    return finish(folder,rec,{'histories.csv':table})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',type=Path)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    if opt.base or opt.out:
        require(opt.base and opt.out,'Both directories')
        result = run(opt.base,opt.out)
        if opt.publish:
            write_json(OUT,result)
    else:
        require(not opt.publish,'Full run required')
        result = validate(read(OUT))
    print(len(result['cases']),result['history'])
