"""#890. How many dates could account for the aggregate score shortfall?"""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_industry_score_support as old
from .record import ROOT, VERIFY, digest, read, require, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_industry_episode_bound_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = [*old.FILES,old.PUBLIC,REG,Path(__file__).resolve(),
         ROOT/'tests/test_lc_dispatch_industry_episode_bound.py']


def code():
    require(read(REG)['id']==890,'Original support diagnostic')
    return old.old.basis.canonical(fingerprints(FILES))


def advance(z,row):
    """Min-plus update. Keep both last letters for the March 2026 opening."""
    return np.min(z[...,None,:]+row,axis=1)


def cardinality(gaps):
    """One state per affected count, previous labels and score dimension."""
    d = gaps[0].shape[-1]
    z = np.zeros((1,8,8,d))
    for row in gaps:
        picked = np.full((len(z)+1,8,8,d),np.inf)
        picked[1:] = advance(z,0.)
        picked[:-1] = np.minimum(picked[:-1],advance(z,row.reshape(-1,8,8,d)))
        z = picked
    return z.min((1,2))


def masks(gaps,chunk=128):
    """Independent reversed recursion, enumerate every change mask globally."""
    n = len(gaps)
    d = gaps[0].shape[-1]
    opt = np.full((2,n+1,d),np.inf)
    for start in range(0,2**n,chunk):
        ids = np.arange(start,min(start+chunk,2**n))
        removed = (ids[:,None]>>np.arange(n)) & 1
        count = removed.sum(1)
        blocks = removed[:,0]+(np.diff(removed,axis=1)>0).sum(1)
        z = np.zeros((len(ids),1,8,d))
        for j in reversed(range(n)):
            row = gaps[j].reshape(-1,8,8,d)
            share = (1-removed[:,j]).reshape(-1,1,1,1,1)
            z = (row*share+z[:,None,:,:,:]).min(axis=3)
            require(z.shape==(len(ids),8 if len(gaps[j])==512 else 1,8,d),'Suffix order')
        a = z.min((1,2))
        np.minimum.at(opt[0],count,a)
        np.minimum.at(opt[1],count[blocks<=1],a[blocks<=1])
    return opt

def bounds(gaps):
    unlinked = np.sort(np.array([row.min(0) for row in gaps]),axis=0)
    outside = np.vstack([unlinked.cumsum(0)[::-1],np.zeros((1,unlinked.shape[1]))])
    by_n = cardinality(gaps)
    other,block = masks(gaps)
    require(np.max(abs(by_n-other))<old.TOL and (block>=by_n-old.TOL).all()
            and (by_n>=outside-old.TOL).all() and np.isfinite(block).all(),'DP versus mask replay')
    return dict(unshared=outside,any=by_n,block=block)


def summarize(table):
    n = len(table)-1
    result = {}
    for tag,allow in [('exact',0.),('favorable',1.)]:
        band = (n-np.arange(n+1))[:,None]*allow*np.array(old.RADII[:5])
        rest = table-band
        idx = (rest<=old.TOL*n).argmax(0)
        result[tag] = dict(first=idx.tolist(),boundary=rest[idx,np.arange(5)].tolist(),
                           prior=[float(rest[i-1,j]) if i else None for j,i in enumerate(idx)])
    return result


def compute(lab,ed):
    signed = code()
    source = read(old.PUBLIC)
    old.verify(source)
    file = lab/'夜间_20261229'/'核心核价'/f'support889{ed}.json'
    require(digest(file)==source['detail'],'Immutable observations and every archived outcome')
    data = read(file)
    gaps = [np.asarray(y)[:5]-np.asarray(block)[:,:5] for y,block in
            zip(data['truth'],data['values'],strict=True)]
    require(len(gaps)==14 and [i for i,z in enumerate(gaps) if len(z)==512]==[10],'March delay')
    result = bounds(gaps)
    for i,name in enumerate(old.NAMES[:5]):
        r = source['summary'][name]
        require(abs(r['observed']-r['highest']-result['any'][0,i]/14.)<old.TOL,
                'Recover #889 excess without free dates')
    private = file.with_name(f'episode890{ed}.json')
    old.old.basis.seal(private,{k:v.tolist() for k,v in result.items()})
    require(code()==signed,'Same sources')
    return dict(id=890,code=signed,detail=digest(private),columns=list(old.NAMES[:5]),
                cases={k:summarize(v) for k,v in result.items()})

def verify(x):
    require(x['id']==890 and x['code']==code() and len(bytes.fromhex(x['detail']))==32 and
            x['columns']==list(old.NAMES[:5]),'Episode aggregate')
    c = x['cases']
    for k in ('exact','favorable'):
        for i in range(5):
            col = [c[z][k]['first'][i] for z in ('unshared','any','block')]
            require(sorted(col)==col and 0<=min(col)<=max(col)<=14,'Nested scope')
        for z in c.values():
            w = z[k]
            for j,t in enumerate(w['first']):
                require(t>=z['favorable']['first'][j] and w['boundary'][j]<=old.TOL*14 and
                        (w['prior'][j] is None if t==0 else w['prior'][j]>old.TOL*14),'Boundary')
    return {k:[v[g]['first'] for g in ('exact','favorable')] for k,v in c.items()}


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda z:Path(z).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Publish only signed double replay')
    if a.lab:
        require(not a.lab.is_relative_to(ROOT),'Private outside repository')
        x = compute(a.lab,'A')
        require(x==compute(a.lab,'B'),'Identical D and date clocks')
        print(verify(x))
        if a.publish:
            old.old.basis.seal(PUBLIC,x)
    else:
        print(verify(read(PUBLIC)))
