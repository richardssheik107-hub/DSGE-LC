"""Finite-history restriction implied by three active two-point innovations in a linear policy.

Subtract delta times realized growth from the reported growth target.
Allow any fixed 0 <= delta <= 1 and arbitrary (not necessarily symmetric) support.
Compute a lower bound on the remaining maximum discrepancy in log points.
"""
import argparse
from heapq import heappush, heappop
from pathlib import Path
import numpy as np

from . import announcement_gap as a
from .record import (VERIFY,read,rows,require,close,fingerprints,check_hashes,
                     private_directory,finish,write_json)

FILES = [*a.FILES,a.OUT,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_discrete_signal_20261220.json'
PLAN = dict(cards=[4,8,16],eps=1e-7,windows=['all','omit','published','joint'],
            note='A common contraction, no dates selected by model fit. Four, eight or sixteen '
                 'unrestricted scalar values. Lower and upper bounds on a relaxation only. '
                 'Annual or time-varying parameters and continuous shocks are not restricted.')


def hit(lo,hi,r=0.):
    """Greedy minimum exact hitting set and equally large disjoint interval witness."""
    order = np.argsort(hi,kind='stable')
    last = -np.inf
    chosen = []
    for i in order:
        if last<lo[i]-r:
            last = hi[i]+r
            chosen.append(int(i))
    return chosen


def cost(lo,hi,m):
    """Min common half-width for at most m points, with a finite list of possible breakpoints."""
    if len(lo)<=m or len(hit(lo,hi))<=m:
        return 0.
    B = np.sort((lo[:,None]-hi[None,:]).ravel())
    i,j = int(np.searchsorted(B,0,side='right'))-1,len(B)-1
    while j>i+1:
        k = (i+j)//2
        if len(hit(lo,hi,.5*B[k]+1.e-13))<=m:
            j = k
        else:
            i = k
    val = float(B[j]*.5)
    require(val>0. and len(hit(lo,hi,val+1.e-12))<=m and
            len(hit(lo,hi,max(0.,val-1.e-12)))>m,'Width bracket')
    return val


def box(data,d):
    # Inputs are two endpoint bounds: R, and R-Y. The exact extrema are affine in d.
    return (1-d)*data[:2]+d*data[2:]


def hull(data,left,right):
    L,H = box(data,left),box(data,right)
    return np.minimum(L[0],H[0]),np.maximum(L[1],H[1])


def solve(data,m,eps=PLAN['eps']):
    require(data.ndim==2 and data.shape[0]==4 and np.isfinite(data).all() and
            (data[0]<=data[1]).all() and (data[2]<=data[3]).all(),'Intervals')
    heap = []
    def score(d):
        return cost(*box(data,d),m),d
    best = min(score(d) for d in (0.,.5,1.))
    def insert(l,h):
        lo,hi = hull(data,l,h)
        heappush(heap,(cost(lo,hi,m),l,h))
    insert(0.,1.)
    while best[0]-heap[0][0]>eps:
        _,l,h = heappop(heap)
        q = (l+h)/2
        require(q>l and q<h,'Subdivision')
        best = min(best,score(q))
        insert(l,q)
        insert(q,h)
    lb = max(0.,heap[0][0]-2.e-12)
    # Verify all disjoint witnesses, not just the box attaining the minimum.
    cells = sorted((l,h) for _,l,h in heap)
    require(cells[0][0]==0. and cells[-1][1]==1. and all(x[1]==y[0] for x,y in
           zip(cells[:-1],cells[1:],strict=True)),'Incomplete cover')
    if lb>0:
        for l,h in cells:
            lo,hi = hull(data,l,h)
            ids = hit(lo,hi,lb)
            require(len(ids)>m and np.all(hi[ids[:-1]]+2*lb<lo[ids[1:]]),'Separation')
    hi,at = best
    lower,upper = box(data,at)
    supports = upper[hit(lower,upper,hi+1.e-12)]+hi+1.e-12
    require(len(supports)<=m and np.all(np.any((supports[None]>=lower[:,None]-hi-2e-12)&
            (supports[None]<=upper[:,None]+hi+2e-12),axis=1)),'Attainment')
    return dict(size=m,low=float(lb),high=float(hi),at=float(at),cells=len(cells),
                fixed=score(1.)[0],needed_at_one=len(hit(*box(data,1.)))),cells


def samples(base,panel):
    books = dict(a.source(base,panel))
    file = base/'合同与生产_20261220/排产分解/正式核验/monthly.csv'
    released = rows(file,read(a.unit.pi.empirical.OUT)['local_sha256'][file.name])[:28]
    in_month = {t['month'] for t in released if t['issue'][:7]==t['month']}
    require(len(in_month)==26,'Vintage rule')
    # R = log(F/Q0); Y = log(Q1/Q0). At delta=1 the shared base cancels.
    physical = {x['month']:(float(x['low']),float(x['high'])) for x in
                rows(panel/'matched.csv',read(a.unit.OUT)['local_sha256']['matched.csv'])}
    for name,src in books.items():
        for w in PLAN['windows']:
            x = []
            for k,_,y,f,yl,yh,fl,fh in src:
                if w in ('omit','joint') and k in a.PLAN['skip']['both']:
                    continue
                if w in ('published','joint') and k not in in_month:
                    continue
                L,H = physical[k] if name=='physical' else (yl-fh,yh-fl)
                require(L-1e-12<=y-f<=H+1e-12,'Print interval')
                x.append((fl,fh,-H,-L))
            yield name,w,np.array(x).T


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['results'])==a.PLAN['samples'],'Samples')
    for name,u in v['results'].items():
        require(list(u)==PLAN['windows'],'Window')
        for block in u.values():
            require([r['size'] for r in block['bounds']]==PLAN['cards'] and
                    block['n']>0 and (name=='physical' or block['n']>=24),'Scope')
            prev = np.inf
            for r in block['bounds']:
                require(0<=r['low']<=r['high']+1.e-12 and r['high']-r['low']<=PLAN['eps']+3.e-12 and
                        r['high']<=r['fixed']+1.e-12 and r['high']<=prev+2.e-7 and
                        0<=r['at']<=1. and r['cells']>=1,'Bounds')
                prev = r['high']
    return v


def run(base,panel,out):
    private_directory(out)
    sig = fingerprints(FILES)
    result,regions = {},[]
    for name,w,x in samples(base,panel):
        rec = dict(n=x.shape[1],bounds=[])
        for m in PLAN['cards']:
            r,cells = solve(x,m)
            rec['bounds'].append(r)
            for l,h in cells:
                regions.append(dict(name=name,window=w,size=m,left=l,right=h,lower=r['low']))
        result.setdefault(name,{})[w] = rec
        print(name,w,x.shape[1],[(round(t['low'],6),t['cells']) for t in rec['bounds']],flush=True)
    return finish(out,validate(dict(sha256_lf=sig,plan=PLAN,results=result)),{'cells.csv':regions})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('base','panel','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    opts = cli.parse_args()
    v = run(opts.base,opts.panel,opts.out)
    if opts.publish:
        write_json(OUT,validate(v))
