"""Frozen internal schedules versus prior inventory in ten-outcome windows."""
import argparse
from pathlib import Path

import numpy as np

from . import plan_levels as pl, ratio_joint as rj
from .record import (VERIFY,check_hashes,fingerprints,finish,private_directory,read,require,write_json)

jc = rj.jc
OUT = VERIFY/'lc_evidence_internal_plans_20261225.json'
FILES = list(dict.fromkeys([*pl.FILES,pl.OUT,*rj.FILES,rj.OUT,Path(__file__).resolve()]))
FIELDS = ['plan','miss','total','changes','base','error','log_total']
STARTS = dict(first=[20,36,60,76,92],long=list(range(20,229,16)))
PLAN = dict(guide=pl.ex.PLAN['model'],windows=STARTS,weights=[.5,0.,1.],length=10,metrics=FIELDS,
            criteria='Descriptive only. Change of plan negative, raw miss negative, '
                     'also compare plan change with the ten empirical leave-one-out values. '
                     'Controlled comparison includes prior spot and basis, not CPI.')


def project(M,c):
    if c is None:
        return M-M.mean(1,keepdims=True)
    U,R = np.linalg.qr(c)
    require(abs(R.diagonal(axis1=1,axis2=2)).min()>1.e-12,'Rank of quote controls')
    return M-U@(U.transpose(0,2,1)@M)


def metrics(x,q,p,controls):
    # q has the two initial levels; p[t-1] targets q[t]. Realized plant forecasts are unavailable.
    y = q[:,2:]/q[:,1:-1]-1.
    f = p[:,1:-1]/q[:,1:-1]-1.
    e = (q[:,2:]-p[:,1:-1])/q[:,1:-1]
    a = np.log(p[:,1:-1]/p[:,:-2])
    b = np.log(p[:,:-2]/q[:,1:-1])
    h = np.log(q[:,2:]/p[:,1:-1])
    M = np.stack((x,f,e,y,a,b,h,np.log1p(y)),2)
    X = project(M,controls)
    raw = X[:,:,0]
    S = np.linalg.norm(X[:,:,[3,7]],axis=1)*np.linalg.norm(raw,axis=1)[:,None]
    require(S.min()>1.e-16,'Flat production or inventory')
    scores = np.einsum('nt,ntd->nd',raw,X[:,:,1:])/S[:,[0,0,0,1,1,1,1]]
    np.testing.assert_allclose(scores[:,0]+scores[:,1],scores[:,2],rtol=0.,atol=1.e-11)
    np.testing.assert_allclose(scores[:,3:6].sum(1),scores[:,6],rtol=0.,atol=1.e-11)
    return scores


def sample(z,design):
    times = STARTS[design]
    def get(k):
        return np.concatenate([z[k][:,t:t+12] for t in times])
    q,p = get('q'),get('planned')
    F,P = get('forward'),get('spot')
    require(min(q.min(),p.min(),F.min(),P.min())>0.,'Log levels')
    np.testing.assert_allclose(get('state')[:,1:,17],p[:,:-1],atol=1.e-13,rtol=0.)
    A = np.stack((np.ones_like(P[:,1:-1]),np.log(P[:,1:-1]/P[:,:-2]),
                  np.log(F[:,1:-1]/P[:,1:-1])),axis=2)
    affected = (~get('passed')).any(1)
    for weight in PLAN['weights']:
        stock = (1.-weight)*get('inv')+weight*get('physical')
        require(stock.min()>0.,'Stock')
        x = stock[:,1:-1]/stock[:,:-2]-1.
        for k,control in [('raw',None),('quoted',A)]:
            yield weight,k,metrics(x,q,p,control),affected


def summary(scores,bad,mode,observation):
    keys = ['raw'] if mode=='raw' else ['close','settlement']
    bounds = [v for k in keys for v in observation[k]['omit']['plan_change']]
    lo,hi = min(bounds),max(bounds)
    rev = scores[:,3]<0
    miss = scores[:,1]<0
    inside = (scores[:,3]>=lo)&(scores[:,3]<=hi)
    return dict(n=len(bad),bad=int(bad.sum()),min=scores.min(0).tolist(),
                max=scores.max(0).tolist(),median=np.median(scores,0).tolist(),mean=scores.mean(0).tolist(),
                negative_change=int(rev.sum()),negative_miss=int(miss.sum()),negative_both=int((rev&miss).sum()),
                inside=int(inside.sum()),inside_with_bad=int((inside&bad).sum()),bounds=[lo,hi])


def analyze(root,archives,observed):
    logs,rows = [],[]
    for key,rec in zip(rj.CASES,archives,strict=True):
        rule,s,label,d = key
        stats,z,bad = jc.unpack(root,s,label,d,rule)
        require(stats['archive']==rec['archive'] and len(bad)==rec['failures'],'Frozen paths')
        n = rec['paths']
        for wt,mode,values,flags in sample(z,d):
            tag = dict(s=s,label=label,design=d,weight=wt,mode=mode)
            logs.append(dict(**tag,stats=summary(values,flags,mode,observed)))
            for j,vec in enumerate(values):
                k,i = divmod(j,n)
                rows.append(dict(**tag,start=STARTS[d][k],path=i,flagged=bool(flags[j]),
                                 **dict(zip(FIELDS,vec.tolist(),strict=True))))
    return logs,rows


def validate(v):
    check_hashes(v,FILES)
    rj.validate(read(rj.OUT))
    require(v['plan']==PLAN and len(v['reports'])==72,'All policies')
    keys = [(r['s'],r['label'],r['design'],r['weight'],r['mode']) for r in v['reports']]
    require(keys==[(s,l,d,w,m) for _,s,l,d in rj.CASES for w in PLAN['weights']
                   for m in ('raw','quoted')],'All inventory mappings and controls')
    for r in v['reports']:
        a = r['stats']
        require(a['n']==(80 if r['design']=='first' else 448) and
                0<=a['inside_with_bad']<=min(a['bad'],a['inside'])<=a['n'] and
                0<=a['negative_both']<=min(a['negative_change'],a['negative_miss']) and
                max(a['negative_change'],a['negative_miss'],a['inside'],a['bad'])<=a['n'],'Totals')
    return v


def run(root,out):
    private_directory(out)
    cases = rj.validate(read(rj.OUT))['cases']
    observed = pl.validate(read(pl.OUT))['results']['primary']
    reports,rows = analyze(root,cases,observed)
    v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),reports=reports))
    return finish(out,v,{'windows.csv':rows})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.root,a.out)
    for r in v['reports']:
        if r['weight']==.5:
            s = r['stats']
            print(r['s'],r['label'],r['design'],r['mode'],s['negative_change'],s['inside'],s['median'])
    if a.publish:
        write_json(OUT,v)
