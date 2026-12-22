"""Independent convolution for the 20-date diagnostic, with alternative measurement targets."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from . import short_chain as sc
from .record import (VERIFY, check_hashes, close, digest, fingerprints, private_directory,
                     read, require, write_json)

OUT = VERIFY/'lc_evidence_short_chain_check_20261222.json'
FILES = [*sc.FILES,sc.OUT,Path(__file__).resolve()]
PLAN = dict(clocks=['tenth','minus','plus','monthly'],quotes=['close','settle'],
            seeds=[sc.PLAN['seed'],202612228402],paths=16384,blocks=16,
            note='Threshold sensitivity, not intramonth model observations. '
                 'Log premiums against CPI-real spot; threshold directions fixed across all rows.')


def trial(a,signs):
    prices = []
    for part in np.split(signs,PLAN['blocks']):
        # Independent causal moving average; obtain the one-step forecast by
        # subtracting only the future impact, without reading the F row.
        p = sum(lfilter(col,[1.],part[:,:,j],axis=1) for j,col in enumerate(a[:,0].T))
        now = np.diff(p[:,47:68],axis=1)
        nxt = np.diff(p[:,48:],axis=1)
        basis = nxt-np.einsum('ijk,k->ij',part[:,49:],a[0,0])
        def correlation(x,y):
            def scale(t):
                return (t-t.mean(1)[:,None])/np.std(t,axis=1)[:,None]
            return np.mean(scale(x)*scale(y),axis=1)
        prices.append(np.stack((correlation(now,basis),correlation(basis,nxt))))
    return np.concatenate(prices,axis=1)


def grid():
    data = read(sc.lag.cr.ec.OUT)['results']['chain']
    for clock,p in product(PLAN['clocks'],PLAN['quotes']):
        z = data[clock]['real']['log'][p]
        yield f'{clock}_{p}',[z[k]['corr'] for k in ['now','next']]


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['targets']==dict(grid()),'Scenarios')
    prior = sc.validate(read(sc.OUT))
    require(len(v['results'])==len(PLAN['seeds'])*len(prior['cases']),'Number of policies')
    for row,(seed,case) in zip(v['results'],product(PLAN['seeds'],prior['cases']),strict=True):
        require((row['seed'],row['rule'],row['adjust'])==(seed,case['rule'],case['adjust'])
                and list(row['joint'])==list(v['targets']),'Design')
        require(all(0<=n<=PLAN['paths'] for n in row['joint'].values()),'Frequency')
        if seed==sc.PLAN['seed']:
            require(row['joint']['tenth_close']==case['count']['joint'],'Replication')
            for k,x in zip(('now','future'),row['medians'],strict=True):
                close(x,case['quantile'][k][2],1e-10)
    return v


def run(src,out):
    private_directory(out)
    v = dict(sha256_lf=fingerprints(FILES),plan=PLAN,targets=dict(grid()),results=[])
    prior = sc.validate(read(sc.OUT))
    for seed in PLAN['seeds']:
        shocks = (np.random.default_rng(seed).integers(0,2,(PLAN['paths'],69,4))-.5)*2
        for r in prior['cases']:
            p = src/f"{r['rule']}_{r['adjust']}.npy"
            require(digest(p)==r['sha'],'Policy load')
            x,y = trial(np.load(p,allow_pickle=False),shocks)
            joint = {k:int(((x>=a)&(y<=b)).sum()) for k,(a,b) in v['targets'].items()}
            v['results'].append(dict(seed=seed,rule=r['rule'],adjust=r['adjust'],joint=joint,
                                     medians=[float(np.median(s)) for s in (x,y)]))
    write_json(out/'audit.json',validate(v))
    return v


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--source',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.source,args.out)
    if args.publish:
        write_json(OUT,result)
