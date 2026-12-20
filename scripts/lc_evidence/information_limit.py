"""Necessary correlation constraints even for an unrestricted, hindsight output signal."""
import argparse
from pathlib import Path

import numpy as np

from . import outlook_d_report as replay, outlook as source
from .record import (VERIFY,check_hashes,close,finish,fingerprints,private_directory,
                     read,require,rows,write_json)

OUT = VERIFY/'lc_evidence_information_limit_20261220.json'
FILES = [Path(__file__).resolve(),source.OUT,replay.OUT]
TOL = 1e-10


def floor(a,b):
    """Lower bound on price-output correlation, for specified signal correlation minima."""
    require(-1<=a<=1 and -1<=b<=1,'Unit correlations')
    return float(np.cos(min(np.pi,np.arccos(a)+np.arccos(b))))


def box_min(bounds1,bounds2):
    """Conservative lower correlation using a common shift and all endpoint products."""
    a,b = [np.asarray(z,dtype=float) for z in (bounds1,bounds2)]
    require(a.shape==b.shape and a.ndim==2 and a.shape[0]==2 and np.all(a[1]>=a[0])
            and np.all(b[1]>=b[0]),'Ordered intervals')
    a,b = a-a.mean(),b-b.mean()
    low = np.min(a[:,None,:]*b[None,:,:],axis=(0,1)).sum()
    low -= a.shape[1]*np.outer(a.mean(axis=1),b.mean(axis=1)).max()
    scale = np.linalg.norm(abs(a).max(axis=0))*np.linalg.norm(abs(b).max(axis=0))
    if low<=0 or scale==0:
        return -1.
    return float(min(1.,low/scale))


def inputs(t):
    def col(k):
        return np.array([float(r[k]) for r in t])
    v = col('real')
    p = col('forecast_half_pp')
    y = col('actual_pct')
    h = col('half_pp')
    f = np.log1p(np.vstack([col('low')-p,col('high')+p])/100)
    g = np.log1p(np.vstack([y-h,y+h])/100)
    return box_min(f,g),box_min(f,[v,v])


def witness(r,a):
    """Highest price correlation attainable in the centered space for output alignment >= a."""
    require(np.all(abs(r)<=1) and -1<=a<=1,'Domain')
    first = np.maximum(r,a)
    second = np.sqrt(np.maximum(0.,1-first*first))
    result = first*r+second*np.sqrt(np.maximum(0.,1-r*r))
    target = np.cos(np.maximum(0.,np.arccos(r)-np.arccos(a)))
    require(np.max(abs(target-result))<1e-10,'Two evaluations')
    return result


def validate(v):
    check_hashes(v,FILES)
    market = source.validate(read(source.OUT))['stats']
    ref = replay.validate(read(replay.OUT))
    require(list(v['cases'])==['all','split'],'Two windows')
    for tag,t in v['cases'].items():
        m = market[tag]
        grid = ref if tag=='all' else ref['split']
        require(t['n']==m['n'] and t['weak_a']<=t['a'] and t['weak_b']<=t['b'],'Controls')
        close(t['a'],m['forecast_release'])
        close(t['b'],m['price_plan'])
        close(t['cut'],floor(t['a'],t['b']))
        close(t['weak_cut'],floor(t['weak_a'],t['weak_b']))
        for u,w in zip(t['arms'],grid['arms'],strict=True):
            require(u['arm']==w['arm'] and 0<=u['possible']<=u['upper']<=w['n']
                    and -1<=u['median_cap']<=1 and t['cut']<=m['actual']+TOL,'Screen')
        require(t['same']<=min(r['possible'] for r in t['arms']),'Matched paths')
    return v


def run(folder,history,out):
    v = read(replay.OUT)
    ref = read(source.OUT)
    src = rows(folder/'clock.csv',ref['local_sha256']['clock.csv'])
    cases,local,sets = {},[],[]
    for key,name in [('all','history.csv'),('split','split_history.csv')]:
        w = ref['summary']['stats'][key]
        a,b = w['forecast_release'],w['price_plan']
        selected = [t for t in src if t['month'] in v['support'][key]['dates']]
        require([r['month'] for r in selected]==v['support'][key]['dates'],'Dates')
        c,d = inputs(selected)
        cut,weak = floor(a,b),floor(c,d)
        records = rows(history/name,v['local_sha256'][name])
        require([(int(z['arm']),int(z['pair'])) for z in records]==[(i,k) for i in range(7)
                for k in range(256)],'Complete paired grid')
        x = np.array([float(z['total']) for z in records]).reshape(7,256)
        cap = witness(x,a)
        mask = x>=cut-TOL
        require(np.array_equal(mask,cap>=b-TOL),'Reverse bound')
        arms = []
        for i,r in enumerate(x):
            arms.append(dict(arm=i,possible=int(mask[i].sum()),upper=int(np.sum(r>=weak-TOL)),
                             median_cap=float(np.median(cap[i]))))
            for j in range(256):
                local.append(dict(sample=key,arm=i,pair=j,r=r[j],cap=cap[i,j],possible=mask[i,j]))
        sets.append(mask)
        cases[key] = dict(n=w['n'],a=a,b=b,cut=cut,weak_a=c,weak_b=d,weak_cut=weak,arms=arms,
                          same=int(np.all(mask,axis=0).sum()))
    t = validate(dict(sha256_lf=fingerprints(FILES),cases=cases,
                      jointly_possible=[int(x.sum()) for x in sets[0]&sets[1]]))
    return finish(private_directory(out),t,{'limits.csv':local})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('folder','history','out'):
        cli.add_argument('--'+k,type=Path)
    cli.add_argument('--publish',action='store_true')
    p = vars(cli.parse_args())
    publish = p.pop('publish')
    if any(p.values()):
        require(all(p.values()),'Complete inputs')
        v = run(**p)
        if publish:
            write_json(OUT,v)
    else:
        require(not publish,'Full run required')
        v = validate(read(OUT))
    for tag,t in v['cases'].items():
        print(tag,t['cut'],t['weak_cut'],t['arms'][0])
