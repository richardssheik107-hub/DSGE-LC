"""Disjoint repricing of one monthly price signal, conditional sign check and fixed local designs."""
import argparse
import csv
from pathlib import Path

import numpy as np

from . import moment_span as ms, quote_clock_check as qc
from .record import (ROOT,VERIFY,check_hashes,digest,fingerprints,finish,months,private_directory,
                     read,require,write_json)

OUT = VERIFY/'lc_evidence_quote_updates_20261225.json'
DOC = ROOT/'references/lc_evidence_quote_updates_plan_20261225.json'
PLAN = read(DOC)
FILES = list(dict.fromkeys([*ms.FILES,ms.OUT,*qc.FILES,qc.OUT,DOC,Path(__file__).resolve()]))
QUOTES = [PLAN['primary'],PLAN['check']]
LABELS = ['PP','PF','FP','FF']


def series(path):
    require(digest(path)==qc.validate(read(qc.OUT))['local_sha256']['links.csv'],'Source prices')
    with path.open(encoding='utf-8-sig',newline='') as f:
        body = [r for r in csv.DictReader(f) if r['kind']=='rank']
    data = {}
    for q in QUOTES:
        steps = [d for interval in PLAN['days'] for d in interval]
        days = months(PLAN['dates'][0][0],PLAN['dates'][1][1])
        pairs = []
        for date in days:
            r = [a for a in body if a['quote']==q and a['month']==date and int(a['key']) in steps]
            r.sort(key=lambda x:int(x['key']))
            require([int(a['key']) for a in r]==steps and len({a['contract'] for a in r})==1
                    and all(a['current'][:7]==date for a in r)
                    and all(a['current']<b['current'] for a,b in zip(r,r[1:])),'Same contract and ordered dates')
            x = np.array([[float(a[k]) for k in ('spot','future')] for a in r])
            pairs.append(x[1::2]-x[::2])
        data[q] = np.stack(pairs)
    np.testing.assert_array_equal(data[QUOTES[0]][:,:,0],data[QUOTES[1]][:,:,0])
    return data


def terms(x):
    # (...,month,early/late,spot/future) -> (...,month,early asset x late asset)
    require(x.shape[-2:]==(2,2) and np.isfinite(x).all(),'Two quote updates')
    norm = np.linalg.norm(x,axis=-3,keepdims=True)
    z = np.divide(x,norm,out=np.zeros_like(x,dtype=float),where=norm>0)
    v = (z[...,0,:,None]*z[...,1,None,:]).reshape(*x.shape[:-2],4)
    return v,(norm==0.).any(axis=(-3,-2,-1))


def exact(a):
    # The statistic is unchanged by a global sign reversal. Keep the last sign fixed.
    n = len(a)
    require(1<n<=21,'Sample length')
    target = abs(a.sum(0)).max()
    total = 2**(n-1)
    hit = 0
    for i in range(0,total,8192):
        j = np.arange(i,min(total,i+8192))
        signs = 1.-2.*((j[:,None]>>np.arange(n))&1)
        hit += int((abs(signs@a).max(1)>=target-1.e-13).sum())
    return dict(p=hit/total,hit=hit,distinct=total)


def observed(x):
    a,zero = terms(x)
    require(not zero,'Undefined observed update')
    v = a.sum(0)
    rec = dict(n=len(x),moments=v.tolist(),stat=float(abs(v).max()),winner=int(abs(v).argmax()))
    if len(x)==21:
        idx = ~np.eye(len(x),dtype=bool)
        omitted,flat = terms(x[np.where(idx)[1].reshape(len(x),-1)])
        require(not flat.any(),'Degenerate deletion')
        values = omitted.sum(1)
        rec.update(exact=exact(a),lower=values.min(0).tolist(),upper=values.max(0).tolist())
    return rec


def price_map(s,label):
    H = ms.native(s,label)
    spot = H[0,0,0]
    future = spot+H[0,0,3]
    np.testing.assert_allclose(future,H[0,1,0],atol=1.e-10,rtol=0.)
    return np.vstack((spot,future))


def simulate(weights,prob,n,seed):
    rng = np.random.default_rng(seed)
    sims,flat = [],0
    for k in range(0,n,1024):
        shape = (min(1024,n-k),21,4)
        signs = rng.integers(2,size=shape)*2.-1.
        pos = rng.random(shape)
        p,r = prob
        # Component 4 is collateral with no first-order physical price response.
        t = np.stack((pos<p,(pos>=p)&(pos<p+r)),axis=2)
        changes = (signs[:,:,None,:3]*t[:,:,:,:3])@weights.T
        v,z = terms(changes)
        sims.append(abs(v.sum(1)).max(1))
        flat += int(z.sum())
    return np.concatenate(sims),flat


def assess(full,blocks):
    idx = full[QUOTES[0]]['winner']
    a = np.sign(full[QUOTES[0]]['moments'][idx])
    direction = all(min(v['lower'][idx]*a,v['upper'][idx]*a)>0 for v in full.values())
    large = min(v['stat'] for v in full.values())>max(b['q95'] for b in blocks)
    conditional = max(v['exact']['p'] for v in full.values())<=.05
    return dict(common_direction=bool(direction),above_all=bool(large),both_sign_tests=bool(conditional),
                discrepancy=bool(direction and large and conditional))


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['full'])==list(v['short'])==QUOTES and
            all(v['full'][q]['n']==21 and v['short'][q]['n']==4 for q in QUOTES),'Sample')
    require(len(v['blocks'])==18 and v['verdict']==assess(v['full'],v['blocks']),'All comparisons')
    return v


def run(path,out):
    private_directory(out)
    x = series(path)
    early = {q:observed(d[:21]) for q,d in x.items()}
    late = {q:observed(d[21:]) for q,d in x.items()}
    blocks = []
    for s in ms.PLAN['factors']:
        for label in ms.PLAN['arms']:
            H = price_map(s,label)
            for prob in PLAN['allocations']:
                z,count = simulate(H,prob,PLAN['replications'],PLAN['seed'])
                blocks.append(dict(s=s,label=label,prob=prob,empty=count,
                                   q95=float(np.quantile(z,.95,method='higher')),
                                   tails={q:int((z>=a['stat']-1.e-13).sum()) for q,a in early.items()}))
    v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),full=early,short=late,blocks=blocks,
                      verdict=assess(early,blocks)))
    print(early,late,v['verdict'])
    return finish(out,v,{})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--links',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.links,a.out)
    if a.publish:
        write_json(OUT,v)
