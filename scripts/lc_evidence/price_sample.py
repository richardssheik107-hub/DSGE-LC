"""Expected and realized co-movement bounds applying to all amplitude combinations."""
import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh
from scipy.stats import beta

from . import price_output as po
from .record import (HERE,VERIFY,check_hashes,close,fingerprints,finish,
                     private_directory,read,require,rows)

SCOPE=HERE/'price_sample_scope.json'
PLAN=read(SCOPE)
OUT=VERIFY/'lc_evidence_price_sample_20261219.json'
FILES=[*po.FILES,po.OUT,SCOPE,Path(__file__).resolve()]


def upper(count,n):
    return float(beta.isf(PLAN['alpha'],count+1,n-count)) if count<n else 1.


def stats(a):
    return float(a['corr']/np.sqrt(a['ratio']))


def gram(p,q):
    """One quadratic form per tape, with no projection across tapes."""
    x=p-p.mean(axis=1,keepdims=True)
    y=q-q.mean(axis=1,keepdims=True)
    v=y.transpose(0,2,1)@y
    r=x.transpose(0,2,1)@y
    return (r+r.transpose(0,2,1))*.5,v


def sample(A,B,threshold):
    n=PLAN['per_seed']
    chunk=PLAN['chunk']
    require(n%chunk==0 and np.max(np.abs(A[:,3::4]))<1e-11 and
            np.max(np.abs(B[:,3::4]))<1e-11,'Inactive collateral column')
    records=[]
    for seed in PLAN['seeds']:
        rng=np.random.default_rng(seed)
        same=may=checks=0
        peak=0.
        for j in range(n//chunk):
            signs=rng.integers(2,size=(chunk,35,4))*2.-1
            p,q=[np.stack([signs[:,:,k]@h[:,k::4].T for k in range(3)],axis=-1) for h in (A,B)]
            c,v=gram(p,q)
            h=c-threshold*v
            test=np.linalg.eigvalsh(h)[:,-1]
            # Count singular or borderline cases as possible, deliberately favoring the model.
            cutoff=-1e-12*np.max(np.abs(v),axis=(1,2))
            allowed=test>=cutoff
            may+=int(allowed.sum())
            same+=int(np.sum(h.sum(axis=(1,2))>=0))
            if j in PLAN['check_blocks']:
                z=np.array([eigvalsh(a,b)[-1] for a,b in zip(c,v)])
                require(np.all((z>=threshold)==allowed),'Generalized eigenvalue check')
                checks+=len(z)
                peak=max(peak,float(max(z)))
        records.append(dict(seed=seed,n=n,fixed=same,possible=may,checks=checks,subset_max=peak))
    return records


def run(base,root,out):
    sig=fingerprints(FILES)
    z=po.validate(read(po.OUT))
    a,b,_,kernel=po.responses(base)
    require(kernel==z['kernel'],'Linear reference')
    threshold=z['target']['cov']/z['target']['vq']
    components={k:r['cov']/r['vq'] for k,r in z['components'].items() if r}
    limit=max(components.values())
    omitted=rows(root/'removed.csv',read(po.OUT)['local_sha256']['removed.csv'])
    alternative={r['label']:stats(r) for r in z['compare']}
    exclusions=[dict(kind=x['kind'],start=x['start'],end=x['end'],
                     ratio=stats({k:float(x[k]) for k in ['corr','ratio']})) for x in omitted]
    close(threshold,alternative['all'])
    leads=[]
    for r in z['lag']:
        lag=r['lag']
        idx=np.arange(len(a))
        keep=idx[(idx+lag>=0)&(idx+lag<len(b))]
        x,y=a[keep],b[keep+lag]
        bounds=[po.moment(x[:,i::4],y[:,i::4])/po.moment(y[:,i::4],y[:,i::4]) for i in range(3)]
        leads.append(dict(lag=lag,empirical=stats(r),limit=max(bounds),lower=min(bounds),
                          omega=bounds[0],m=bounds[1],pj=bounds[2]))
    close(leads[3]['limit'],limit)
    cases=sample(a,b,threshold)
    sums={k:sum(row[k] for row in cases) for k in ['n','fixed','possible','checks']}
    summary=dict(sums,empirical=threshold,components=components,maximum=limit,
                 omitted=len(exclusions),min_omitted=min(r['ratio'] for r in exclusions),
                 min_design=min(alternative.values()),variants=alternative,lag=leads,
                 upper_fixed=upper(sums['fixed'],sums['n']),
                 upper_any=upper(sums['possible'],sums['n']))
    rec=dict(sha256_lf=sig,scope=PLAN,summary=summary)
    validate(rec)
    return finish(private_directory(out),rec,{'seeds.csv':cases,'less.csv':exclusions,'lags.csv':leads})


def validate(r):
    check_hashes(r,FILES)
    m=r['summary']
    require(r['scope']==PLAN and m['n']==262144 and m['omitted']==130 and
            0<=m['fixed']<=m['possible']<=m['n'] and m['maximum']==max(m['components'].values())
            and m['checks']==49152 and m['lag'][3]['lag']==0,'Coverage')
    close(m['upper_any'],upper(m['possible'],m['n']),1.e-12)
    close(m['upper_fixed'],upper(m['fixed'],m['n']),1.e-12)
    return m


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['base','prior','out']:
        p.add_argument('--'+k,type=Path)
    x=p.parse_args()
    require(bool(x.base)==bool(x.prior)==bool(x.out),'Use all paths')
    rec=run(x.base,x.prior,x.out) if x.base else read(OUT)
    print(validate(rec))
