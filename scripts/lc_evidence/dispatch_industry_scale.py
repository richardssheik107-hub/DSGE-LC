"""#832. How small can the error in a common installed-capacity proxy be?

The necessary-condition system has three unknown log loadings once the
common capital sequence is eliminated. An attaining cycle proves the lower
bound; reconstructed paths certify the matching upper bound.
"""
import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
from . import (dispatch_industry_basis as basis,dispatch_industry_routes as tables,
               dispatch_v2_reference as ref)
from .record import ROOT, VERIFY, read, digest, require, fingerprints
from model.dsge.parameters import Parameters

FILES = list(dict.fromkeys([*tables.FILES,*ref.FILES,ref.PUBLIC,Path(basis.__file__).resolve(),
                            Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_industry_scale.py']))
PUBLIC = VERIFY/tables.REG.name
REG = tables.REG
NAMES = ('sc','mica','salt')
EPS = 1.e-8
WINDOWS = dict(single29=29,early19=19,later11=11,full43=43,first9=9,later34=34)
MODES = ('month','day')
WIDTHS = {'point':0.,'printed':.5,'wide':5.}


def signature():
    ref.verify(read(ref.PUBLIC))
    p = Parameters()
    require((p.construction_lag,p.depreciation,tuple(p.ramp_weights))==(3,.03,(.45,.80))
            and read(REG)['id']==832,'Survival and ordered cohort weights in D')
    return basis.canonical(fingerprints(FILES))


def extremum(lo,hi,indices,survival):
    """Compute exact log-box half-width by cycles, with original elapsed months."""
    lo,hi,indices = np.asarray(lo,float),np.asarray(hi,float),np.asarray(indices,int)
    n,r = lo.shape
    require(n>=1 and 1<=r<=3 and hi.shape==lo.shape and (lo>0).all() and
            np.isfinite(hi).all() and (lo<=hi).all() and indices.shape==(n,)
            and (np.diff(indices)>0).all(),'Positive physical intervals and time order')
    require(survival is None or 0.<survival<=1.,'Survival restriction')
    q,w = np.log(lo),np.log(hi)
    s,t = np.triu_indices(n) if survival is not None else (np.arange(n),np.arange(n))
    rate = np.log(1. if survival is None else survival)
    v = q[s,:,None]-w[t,None,:]+((indices[t]-indices[s])*rate)[:,None,None]
    g,at = v.max(0),v.argmax(0)
    rings = []
    for size in range(1,r+1):
        for p in permutations(range(r),size):
            if p[0]!=min(p):
                continue
            pairs = tuple(zip(p,p[1:]+p[:1],strict=True))
            rings.append((sum(g[i,j] for i,j in pairs)/(2*size),pairs))
    bound,pairs = max(rings)
    e = max(0.,float(bound))
    # g[i,j]-2e is a lower bound on c_i - c_j, not on c_j - c_i.
    c = np.zeros(r)
    for _ in range(r-1):
        c = np.maximum(c,(g-2*e+c[None,:]).max(1))
    c -= c[0]
    lower,upper = q-e-c,w+e-c
    path = lower.max(1)
    if survival is not None:
        for k in range(1,n):
            path[k] = max(path[k],path[k-1]+(indices[k]-indices[k-1])*rate)
    residual = max(0.,float((path[:,None]-upper).max()),float((lower-path[:,None]).max()),
                   float((g-2*e-c[:,None]+c[None,:]).max()))
    if survival is not None and n>1:
        residual = max(residual,float((np.diff(indices)*rate-np.diff(path)).max()))
    edges = []
    for i,j in pairs:
        ix = at[i,j]
        edges.append([int(i),int(j),int(indices[s[ix]]),int(indices[t[ix]])])
    loc = {int(x):i for i,x in enumerate(indices)}
    check = sum(q[loc[a],i]-w[loc[b],j]+(b-a)*rate for i,j,a,b in edges)/(2*len(edges))
    require(residual<=EPS and abs(max(0.,check)-e)<=EPS,'Common path and limiting cycle')
    return dict(e=e,passes=e<=EPS,cycle=edges if e>EPS else [],error=residual,
                offsets=c.tolist(),log_path=path.tolist())


def challenge(lo,hi,dates,rho):
    # The survey has three named routes, the direct chart only the first two.
    require(lo.shape==hi.shape and lo.shape[0]==len(dates) and lo.shape[1] in (2,3),
            'Only measured layers enter the diagnostic')
    labels = NAMES[:lo.shape[1]]
    steps = np.arange(len(dates))
    results,summaries = {},{}
    for label,which,survival in [('free',slice(None),None),('surviving',slice(None),rho),
                                 *((key,slice(i,i+1),rho) for i,key in enumerate(labels))]:
        def one(idx):
            return extremum(lo[idx,which],hi[idx,which],steps[idx],survival)
        full = one(steps)
        deleted = {d:one(steps!=j)['e'] for j,d in enumerate(dates)}
        require(max(deleted.values())<=full['e']+EPS,'Deleting levels may not tighten restrictions')
        results[label] = dict(**full,deleted=deleted)
        names = (label,) if label in labels else labels
        summaries[label] = dict(e=full['e'],passes=full['passes'],error=full['error'],
                                delete_min=min(deleted.values()),delete_max=max(deleted.values()),
                                deleted_passes=sum(q<=EPS for q in deleted.values()),
                                cycle=[[names[i],names[j],dates[a],dates[b]]
                                       for i,j,a,b in full['cycle']])
    return results,summaries


def compute(lab):
    code = signature()
    panels,proof = tables.load(lab)
    private,public = {},{}
    for key,n in WINDOWS.items():
        z = panels[key]
        require(len(z['month'])==n,'All historical levels')
        private[key],public[key] = {},{}
        for mode in MODES:
            private[key][mode],public[key][mode] = {},{}
            for width,half in WIDTHS.items():
                p,q = challenge(*tables.limits(z,mode,half),z['month'],1.-Parameters().depreciation)
                private[key][mode][width],public[key][mode][width] = p,q
    home = basis.folder(lab)
    f = home/'scales.json'
    basis.seal(f,private)
    report = dict(id=832,code=code,source=proof,private=digest(f),spans=public)
    require(code==signature(),'Unchanged input definitions')
    basis.seal(home/'scales_public.json',report)
    return report


def verify(d):
    require(d['id']==832 and d['code']==signature() and len(bytes.fromhex(d['private']))==32
            and set(d['spans'])==set(WINDOWS),'Signed three-route evidence')
    for key,n in WINDOWS.items():
        v = d['spans'][key]
        for width in WIDTHS:
            for field in ('e','delete_min','delete_max'):
                require(abs(v['month'][width]['free'][field]-v['day'][width]['free'][field])<EPS,
                        'A free common factor absorbs the monthly day count')
        for mode in MODES:
            for name in ('free','surviving',*NAMES):
                prior = np.inf
                for width in WIDTHS:
                    group = v[mode][width]
                    z = group[name]
                    require(0<=z['delete_min']<=z['delete_max']<=z['e']+EPS and
                            0<=z['deleted_passes']<=n and 0<=z['error']<=EPS and
                            z['passes']==(z['e']<=EPS)==(not z['cycle']) and
                            z['e']<=min(prior,group['surviving']['e'])+EPS,'Nested proxy challenges')
                    prior = z['e']
    return {k:[round(g['e']*100,4) for g in x['month']['printed'].values()]
            for k,x in d['spans'].items()}


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda s:Path(s).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Separate input verification')
    q = compute(a.lab) if a.lab else read(PUBLIC)
    print(verify(q))
    if a.publish:
        basis.seal(PUBLIC,q)
