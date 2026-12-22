"""Joint discrepancy of statistic vectors, calibrated on independent synthetic histories.

The screen in marginal_windows reports descriptive directional intersections.
Here use a two-sided test statistic, keep each survey pair, and include new draws.
"""
import argparse
from pathlib import Path

import numpy as np

from . import marginal_windows as mw
from .record import (check_hashes,close,digest,fingerprints,finish,private_directory,read,
                     require,write_json)

mn = mw.mn
FILES = [*mw.FILES,Path(__file__).resolve()]
GROUPS = dict(supply=[0,1],routes=[0,1,2,3],stock=[4,5],quote=[6,7],
              domestic=[0,1,2,3,4,5],shape=list(range(8)),quote_plus=[6,7,8,9],full=list(range(10)))
SOURCES = ['common_last','common_nearest','monthly']
PLAN = dict(experiments=mn.PLAN,seed_fit=202612230211,seeds=[202612230212,202612230213],
            generator='PCG64',fit=65536,each=65536,batch=2048,groups=GROUPS,
            metrics=mw.METRICS,sources=SOURCES,tail='maximum absolute discrepancy from simulated '
            'median divided by simulated IQR. Compute center and scale from separate histories. '
            'Use paired ps and qs. Always retain each source. Same draw across all windows. '
            'Fixed tangent diagnostic; observed prices at different clocks are approximated '
            'by one model monthly price. No design selection or posterior interpretation.')
N = PLAN['each']*len(PLAN['seeds'])


def sources():
    market = read(mn.ms.OUT)['market']
    base = mw.targets()
    return np.array([[market['stocks'][s][k] if k in ('ps','qs') else base[k]
                      for k in mw.METRICS] for s in SOURCES])


def compare(center,width,x,target):
    require((width>0.).all() and np.isfinite(x).all(),'Degenerate scale')
    measure = abs(x-center)/width
    d = abs(target-center)/width
    counts = {}
    for name,cols in GROUPS.items():
        y = measure[:,cols].max(axis=1)
        at = d[:,cols].max(axis=1)
        counts[name] = [int((y>=v).sum()) for v in at]
    return counts


def ceiling(p):
    # For signs e, ||H e|| <= min(|| |H| 1 ||, sqrt(n) ||H||_F).
    # The indicator is centered by construction. Zero columns have no effect.
    def cap(a):
        c = np.count_nonzero(np.any(a!=0.,axis=0))
        return float(min(np.linalg.norm(abs(a).sum(1)),np.sqrt(c)*np.linalg.norm(a)))
    return {k:cap(p[k]) for k in ['p','q','relative','spread','surprise']}


def trial(a,idx,t):
    p = mw.panels(a)
    fit = mw.sample(p,PLAN['seed_fit'],PLAN['fit'],PLAN['batch'])
    q1,med,q3 = np.quantile(fit,[.25,.5,.75],axis=0)
    width = q3-q1
    summed = {k:np.zeros(len(SOURCES),dtype=int) for k in GROUPS}
    log = []
    for seed in PLAN['seeds']:
        test = mw.sample(p,seed,PLAN['each'],PLAN['batch'])
        result = compare(med,width,test,t)
        for label,c in result.items():
            summed[label] += c
            log.append(dict(case=idx,seed=seed,group=label,**dict(zip(SOURCES,c,strict=True))))
    return dict(center=med.tolist(),iqr=width.tolist(),ceiling=ceiling(p),
                counts={k:c.tolist() for k,c in summed.items()}),log


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['name'] in mn.PLAN['names'] and
            len(v['cases'])==len(list(mn.cases())) and v['observed']==sources().tolist() and
            len(set(mw.PLAN['seeds']+PLAN['seeds']+[PLAN['seed_fit']]))==7,'Inputs')
    for item in v['cases']:
        require(len(item['center'])==len(item['iqr'])==len(mw.METRICS) and
                min(item['iqr'])>0 and min(item['ceiling'].values())>0,'Scale')
        require(list(item['counts'])==list(GROUPS),'Groups')
        for k,c in item['counts'].items():
            require(len(c)==3 and 0<=min(c)<=max(c)<=N,'Counts')
            if 4 not in GROUPS[k]:
                require(len(set(c))==1,'Unpaired stock')
    return v


def run(folder,out):
    private_directory(out)
    w,x = mw.load(folder)
    t = sources()
    results = dict(name=w['name'],plan=PLAN,inputs=digest(folder/'audit.json'),
                   sha256_lf=fingerprints(FILES),observed=t.tolist(),cases=[])
    log = []
    for i,a in enumerate(x):
        r,data = trial(a,i,t)
        results['cases'].append(r)
        log.extend(data)
        if i%22==0 or i==98:
            print(w['name'],i+1,r['counts']['shape'],flush=True)
    return finish(out,validate(results),{'seeds.csv':log})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('folder','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    args = cli.parse_args()
    run(args.folder,args.out)
