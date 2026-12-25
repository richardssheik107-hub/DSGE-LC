"""Observed monthly operating-rate versus residual scale, retaining shared rounding errors."""
import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import emp_calendar as c
from .record import (VERIFY,check_hashes,fingerprints,finish,months,private_directory,
                     read,require,write_json)

OUT = VERIFY/'lc_evidence_emp_split_20261225.json'
FILES = [*c.FILES,c.OUT,Path(__file__).resolve()]
HALF = c.PLAN['rate_uncertainty_pp']


def signs(rates):
    """Conservative count guaranteed for any fixed convex weight and half-pp errors.

    For each transition, the sign of the SC change is robust if |d|>1.
    The same test for a fixed-weight mica/salt aggregate changes only where
    the linear combination meets +1 or -1. Strict inequalities mean minima
    are attained at breakpoints. Counting only forced dates gives a lower
    bound even if rounding errors on adjacent pairs are dependent.
    """
    d = np.diff(np.asarray(rates,dtype=int),axis=0).tolist()
    cuts = {Fraction(0), Fraction(1)}
    for _,b,h in d:
        if b!=h:
            for level in (-1,1):
                p = Fraction(level-h,b-h)
                if 0<=p<=1:
                    cuts.add(p)
    def hit(a,x):
        return (a>1 and x< -1) or (a< -1 and x>1)
    points = [(sum(hit(a,p*b+(1-p)*h) for a,b,h in d),p) for p in sorted(cuts)]
    bound,w = min(points)
    return dict(fixed_min=bound,witness=str(w),breaks=len(points),
                moving_min=sum(hit(a,b) and hit(a,h) for a,b,h in d),
                mica=sum(hit(a,b) for a,b,h in d),salt=sum(hit(a,h) for a,b,h in d))


def logmean(a,b):
    # Positive inputs only. Symmetric even for an unchanged component.
    y = np.log(a/b)
    return b*np.divide(np.expm1(y),y,out=np.ones_like(y),where=y!=0.)


def edge(q, lag):
    """Exact aggregation: use the logarithmic mean of *shares*, not tonnes."""
    part = q[:,1:]/q[:,1:].sum(1,keepdims=True)
    w = logmean(part[lag:],part[:-lag])
    w /= w.sum(1,keepdims=True)
    yoy = np.log(q[lag:]/q[:-lag])
    rel = np.log(q[:,0]/q[:,1:].sum(1))
    diff = rel[lag:]-rel[:-lag]
    C = np.column_stack([np.ones(len(w)),-w])
    np.testing.assert_allclose(np.sum(C*yoy,axis=1),diff,rtol=0.,atol=5.e-14)
    return diff,C


def contribution(u,lag,C,factor):
    """Extrema of a linear functional of log levels; each month is chosen once."""
    co = np.zeros_like(u,dtype=float)
    terms = C*factor[:,None]
    co[:-lag] -= terms
    co[lag:] += terms
    v = [float((co*np.log(u+x)).sum()) for x in (-np.sign(co)*HALF,0.,np.sign(co)*HALF)]
    require(v[0]-1.e-12<=v[1]<=v[2]+1.e-12,'Rounding order')
    return v


def measure(u,lag,C,target,idx,driver):
    x,y = driver[idx],target[idx]
    z = x-x.mean()
    scale = np.linalg.norm(z)*np.linalg.norm(y-y.mean())
    require(len(z)>=3 and scale>1.e-16,'No degenerate comparison')
    factor = np.zeros_like(target)
    factor[idx] = z/scale
    corr = float(factor@target)
    lo,mid,hi = contribution(u,lag,C,factor)
    return dict(n=len(y),total=corr,rate=mid,rate_lo=lo,rate_hi=hi,
                residual=corr-mid,residual_lo=corr-hi,residual_hi=corr-lo)


def calculations(root):
    a = c.source(root,'routes')
    pay = c.source(root,'clocks')
    results = {}
    cuts,splits = [],[]
    for key,bounds in c.PLAN['periods'].items():
        cal = months(*bounds)
        data = [r for r in a if r['month'] in cal]
        require([r['month'] for r in data]==cal,'Monthly continuity')
        q = c.positive([[r[k+'_t'] for k in c.ROUTES] for r in data])
        u = c.positive([[r[k+'_pct'] for k in c.ROUTES] for r in data])
        require(HALF==.5 and np.array_equal(u,np.rint(u)),'Whole percentage points')
        stamp = dict(months=len(data),signs=signs(u))
        results[key] = stamp
        for lag in (1,12):
            y,C = edge(q,lag)
            # Retain direct same-month comparisons. 16 levels yield just four
            # annual changes: too few for a stable leave-one-level-out table.
            if len(y)<8:
                continue
            series = {'quantity':y}
            if key in ('prior','extended') and lag==1:
                n = c.PLAN['prior_clocks' if key=='prior' else 'extended_clocks']
                for i in range(1,n+1):
                    panel = [r for r in pay if int(r['rank'])==i and r['month'] in cal]
                    require([r['month'] for r in panel]==cal,'Price dates')
                    price = c.positive([float(r['spot'])/float(r['cpi']) for r in panel])
                    series['price'+str(i)] = np.diff(np.log(price))
            obs = np.sum(C*np.log(u[lag:]/u[:-lag]),axis=1)
            for i,(dy,du) in enumerate(zip(y,obs,strict=True)):
                splits.append(dict(period=key,lag=lag,start=cal[i],end=cal[i+lag],
                                   relative=dy,load=du,residual=dy-du,mica_weight=-C[i,1]))
            for name,v in series.items():
                for j in [-1,*range(len(u))]:
                    x = np.arange(len(y))
                    idx = x[(x!=j)&(x+lag!=j)]
                    cut = measure(u,lag,C,y,idx,v)
                    cuts.append(dict(period=key,lag=lag,source=name,
                                     drop=cal[j] if j>=0 else '',**cut))
                    if j<0 and name in ('quantity','price10'):
                        stamp[name+str(lag)] = cut
            for kind in ('quantity','price'):
                block = [r for r in cuts if r['period']==key and r['lag']==lag
                         and r['source'].startswith(kind)]
                if not block:
                    continue
                stamp[kind+'_range'+str(lag)] = dict(
                    comparisons=len(block),min_n=min(r['n'] for r in block),
                    **{k:[min(r.get(k+'_lo',r[k]) for r in block),
                         max(r.get(k+'_hi',r[k]) for r in block)]
                       for k in ('total','rate','residual')})
    return dict(plan=c.PLAN,sha256_lf=fingerprints(FILES),windows=results,
                n_cuts=len(cuts),n_edges=len(splits)),{'cuts.csv':cuts,'edges.csv':splits}


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==c.PLAN and set(v['windows'])==set(c.PLAN['periods']),'Plan')
    for k,z in v['windows'].items():
        n = len(months(*c.PLAN['periods'][k]))
        b = z['signs']
        require(n==z['months'] and 0<=b['moving_min']<=b['fixed_min']<=min(b['mica'],b['salt'])<n
                and 0<=Fraction(b['witness'])<=1,'Weight bound')
        for j in ([1,12] if n>=20 else [1]):
            p = z['quantity'+str(j)]
            require(abs(p['total']-1.)<1.e-12 and p['n']==n-j
                    and p['rate_lo']<=p['rate']<=p['rate_hi']
                    and abs(p['rate_hi']+p['residual_lo']-1.)<1.e-12,'Attribution')
        if k in ('prior','extended'):
            s = z['price101']
            require(abs(s['rate']+s['residual']-s['total'])<1.e-12 and s['n']==n-1,
                    'Real price covariance')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    info,tables = calculations(args.root)
    validate(finish(private_directory(args.out),info,tables))
    if args.publish:
        write_json(OUT,info)
    else:
        require(info==read(OUT),'Independent calendar rebuild')
    for key,z in info['windows'].items():
        print(key,z['signs'],z['quantity1'],z.get('price101'))

