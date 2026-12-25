"""Overidentifying check if the public announcement is read as the producer's internal plan."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from . import sc_market as sm, sc_plan_signal as signal
from .record import ROOT,VERIFY,check_hashes,fingerprints,finish,private_directory,read,require,rows,write_json

DOC = ROOT/'references/lc_evidence_sc_signal_link_20261225.json'
PLAN = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*sm.FILES,sm.OUT,*signal.FILES,signal.OUT,DOC,Path(__file__).resolve()]))
TOL = sm.t.mo.EPS


def joint(x,y):
    # full growth-price, SC growth-price, price-plan, full-plan, SC-plan
    np.testing.assert_allclose(x[:,1],y[:,1],rtol=0.,atol=1.e-12)
    return np.column_stack([x[:,0],y[:,0],x[:,1],x[:,2],y[:,2]])


def targets(archive):
    src = signal.validate(read(signal.OUT))['local_sha256']
    q = rows(archive/'links.csv',src['links.csv'])
    data = rows(archive/'scores.csv',src['scores.csv'])
    pairs = [r for r in q if r['rank']==PLAN['rank']]
    require([a['month'] for a in pairs]==signal.DATES and len(pairs)==24,'Original dates')
    out = {}
    for w,n in zip(PLAN['timing'],[23,13,10],strict=True):
        keep = [j for j,r in enumerate(pairs) if r['month'] in signal.WINDOWS[w] and r['prior']=='True']
        require(len(keep)==n and all(pairs[j]['release'][:10]<pairs[j]['current'] for j in keep),
                'Announcement timing')
        for u in PLAN['units']:
            tab = {}
            for k in PLAN['tests']:
                s = [a for a in data if a['window']==w and a['subset']=='prior' and a['unit']==u and
                     a['rank']==PLAN['rank'] and a['price']==PLAN['price'] and a['route']==k]
                require(len(s)==n+1 and all(r['status']=='ok' for r in s)
                        and [v['omit'] for v in s]==['',*[pairs[j]['month'] for j in keep]],'Every omission')
                tab[k] = np.array([[float(a[c]) for c in PLAN['names']] for a in s])
            out[w,u] = (keep,tab,joint(tab['primary'],tab['sc']))
    return out


def panels(m,z,d):
    rt,_,gap = sm.t.recover(m,z)
    starts = sm.t.mc.PLAN['starts'][d]
    def pack(u):
        return np.concatenate([u[:,i:i+26] for i in starts])
    q,sc,p,g = [pack(a) for a in (z['q'],rt[:,:,0],z['spot'],z['planned'])]
    np.testing.assert_allclose(g[:,:-1],pack(z['state'][:,:,17])[:,1:],rtol=0.,atol=1.e-12)
    # July 2024 to June 2026. Plan announced for July is the June internal
    # decision. The observations of the other variables are dated July.
    return np.stack([np.diff(np.log(a[:,1:]),axis=1) for a in (p,q,sc)]
                    +[np.diff(np.log(g[:,:-1]),axis=1)],axis=-1),~pack(z['passed']).all(1)


def scores(x):
    z = x-x.mean(1,keepdims=True)
    denom = np.linalg.norm(z,axis=1,keepdims=True)
    require(denom.min()>0.,'Variation')
    p,q,s,g = (z/denom).transpose(2,0,1)
    dot = lambda a,b:(a*b).sum(1)
    h = dot(p,g)
    def parts(y):
        c = dot(y,g)
        r = dot(p,y)
        return np.column_stack([r,h,c,h*c,r-h*c])
    return parts(q),parts(s)


def counts(obs,x,flags):
    lo,hi = obs.min(0),obs.max(0)
    ok = (x>=lo)&(x<=hi)
    box = ok.all(1)
    plane = ConvexHull(obs).equations
    err = (x@plane[:,:-1].T+plane[:,-1]).max(1)
    # A strict outside screen uses negatively/positively oriented facets.
    # Independently check all possible matches against 271's primal and dual.
    potential = np.flatnonzero(box&(err<=3.e-8))
    match = [int(i) for i in potential if sm.t.mo.support(obs[:,None,:],x[i])['distance']<=TOL]
    return dict(n=len(x),single=ok.sum(0).tolist(),box=int(box.sum()),hull=len(match),
                flagged=int(flags.sum()),bad_hull=int(flags[match].sum()),ids=match,
                median=np.median(x,axis=0).tolist(),minimum=x.min(0).tolist(),maximum=x.max(0).tolist())


def run(night,folder,supply,market,archive,out):
    private_directory(out)
    target = targets(archive)
    ref = sm.validate(read(sm.OUT))
    cases,tab = [],[]
    for group,l in sm.CONFIG:
        meta,_ = sm.verify(market,group,l)
        require(all(r['source']==meta['sha'] for r in ref['results'] if r['group']==group and r['label']==l),
                'Same candidates')
        u = []
        for d in sm.PLAN['designs']:
            h,z,m = sm.t.frozen(night/'交互A',folder,supply,group,l,d)
            require(meta['inputs'][d]['archive']==h['archive'],'Same history')
            u.append(panels(m,z,d))
        x,bad = (np.concatenate(a) for a in zip(*u,strict=True))
        require(x.shape==(352,24,4),'All windows')
        for (w,unit),(idx,g,y) in target.items():
            p,s = scores(x[:,idx])
            k = dict(group=group,label=l,span=w,unit=unit)
            # For a fixed model month the simulation is common to both mappings.
            checks = {'joint':counts(y,joint(p,s),bad)}
            for t,b in [('primary',p),('sc',s)]:
                checks[t] = counts(g[t][:,:3],b[:,:3],bad)
                checks[t]['aligned_sign'] = int(((b[:,3]*g[t][0,3])>0).sum())
                checks[t]['aligned_median'] = float(np.median(b[:,3]))
            cases.append(dict(**k,**checks))
            if unit=='monthly':
                for j,(a,b) in enumerate(zip(p,s,strict=True)):
                    tab.append(dict(**k,index=j,failed=bool(bad[j]),py=a[0],ps=b[0],pg=a[1],yg=a[2],sg=b[2]))
    data = {w+'_'+u:dict(size=len(idx),main=x[0].tolist(),lo=x.min(0).tolist(),hi=x.max(0).tolist())
            for (w,u),(idx,g,x) in target.items()}
    return finish(out,validate(dict(sha256_lf=fingerprints(FILES),plan=PLAN,cases=cases,observed=data)),
                  {'panels.csv':tab})


def validate(v):
    check_hashes(v,FILES)
    exp = [(g,l,w,u) for g,l in sm.CONFIG for w in PLAN['timing'] for u in PLAN['units']]
    require(v['plan']==PLAN and [(r['group'],r['label'],r['span'],r['unit']) for r in v['cases']]==exp,
            'Coverage')
    for r in v['cases']:
        for k,n in [('primary',3),('sc',3),('joint',5)]:
            a = r[k]
            require(len(a['median'])==len(a['single'])==n and
                    0<=a['bad_hull']<=a['hull']==len(set(a['ids']))<=a['box']<=min(a['single'])
                    and max(a['single'])<=a['n']==352 and a['flagged']>=a['bad_hull'],'Counts')
        require(r['joint']['hull']<=min(r['sc']['hull'],r['primary']['hull']),'Projected support')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('night','folder','supply','market','archive','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.night,a.folder,a.supply,a.market,a.archive,a.out)
    if a.publish:
        write_json(OUT,v)
