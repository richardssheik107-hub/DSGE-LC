"""Confusable cost-proxy pairs, preserving the original masks and all sign combinations."""
import argparse
from math import log,sqrt
from pathlib import Path

import numpy as np
from scipy.special import expit,logsumexp,ndtr

from . import learnability as a, info_test_oracle as ref
from .record import (HERE,VERIFY,check_hashes,close,fingerprints,finish,private_directory,
                     read,require)

SPEC=HERE/'learnability_oracle_scope.json'
PLAN=read(SPEC)
OUT=VERIFY/'lc_evidence_learnability_oracle_20261219.json'
FILES=list(dict.fromkeys([*a.FILES,a.OUT,*ref.FILES,SPEC,Path(__file__).resolve()]))
fs=a.fs
main=ref.main


def whitened(bank,right):
    left=PLAN['anchor']
    require(main.separation('sigma',left[0],right[0])=='continuous','Overlapping hit intervals')
    observed=[]
    levels=[]
    for scale,loading in (left,right):
        raw=fs.raw_load(bank[main.solo.point('sigma',scale)])
        observed.append(fs.observed(raw,(loading,*fs.LINK[1:])))
        # The full observed spot changes are also visible in every proxy difference.
        pure=raw[:,:,:fs.SHOCKS].copy()
        pure[3]*=loading
        levels.append(pure)
    errors=observed[0][:,fs.SHOCKS:]
    require(np.array_equal(errors,observed[1][:,fs.SHOCKS:]),'Common noise law')
    chol=np.linalg.cholesky(errors@errors.T)
    H=np.stack([np.linalg.solve(chol,x[:,:fs.SHOCKS]) for x in observed])
    d2=float(np.sum((H[0]-H[1])**2))
    # Cross-check using exact rational arithmetic on the binary64 signal columns.
    exact=main.distance(*levels,'original',exact=True)
    z=sum(exact.values())
    close(float(z),d2,1e-11)
    return H,dict(right=right,d2=d2,jensen=float(ndtr(sqrt(d2)/2)),
        below_80=main.certificate(z),parts={k:float(v) for k,v in exact.items()})


def hidden_set(H,count):
    cost=np.arange(1,H.shape[2],4)
    strength=np.sum((H[0]-H[1])**2,axis=0)
    rank=strength/(1+np.sum(H**2,axis=1).mean(axis=0))
    hidden=cost[np.argsort(-rank[cost],kind='stable')[:count]]
    return hidden,np.setdiff1d(np.arange(H.shape[2]),hidden)


def radius(n):
    return sqrt(log(len(PLAN['grid'])/PLAN['family_alpha'])/(8*n))


def simulate(H,pair):
    hidden,revealed=hidden_set(H,PLAN['hidden'])
    rules=[ref.ExactMixture(h[:,hidden]) for h in H]
    direct=ref.signs(len(hidden))
    n=PLAN['per_seed']
    require(n%PLAN['chunk']==0,'Oracle blocks')
    data=[]
    gap=0.
    for seed in PLAN['seeds']:
        rng=np.random.default_rng(seed)
        kind=rng.integers(2,size=n)
        signs=rng.choice([-1.,1.],size=(n,H.shape[2]))
        y=rng.standard_normal((n,H.shape[1]))
        for j,h in enumerate(H):
            y[kind==j]+=signs[kind==j]@h.T
        scores=[]
        for h,rule in zip(H,rules,strict=True):
            residual=y-signs[:,revealed]@h[:,revealed].T
            value=np.concatenate([rule.logdensity(x) for x in np.split(residual,n//PLAN['chunk'])])
            scores.append(value)
            trial=direct@h[:,hidden].T
            for i in PLAN['direct_checks']:
                reference=logsumexp(-.5*np.sum((trial-residual[i])**2,axis=1))
                gap=max(gap,float(abs(reference-value[i])))
        odds=scores[1]-scores[0]
        require(np.isfinite(odds).all() and gap<1e-10,'Mixture check')
        post=expit(abs(odds))
        data.extend(dict(pair=pair,seed=seed,path=i,truth=int(kind[i]),odds=float(odds[i]),
                         correct=int((odds[i]>0)==kind[i]),posterior=float(post[i])) for i in range(n))
    accuracy=np.array([r['posterior'] for r in data])
    result=dict(hidden_zero_based=sorted(int(k//4) for k in hidden),revealed=len(revealed),
        mixture_count=2**len(hidden),max_direct_error=gap,posterior=float(accuracy.mean()),
        n=len(data),mc_se=float(accuracy.std(ddof=1)/sqrt(len(data))),
        empirical=sum(r['correct'] for r in data)/len(data),radius=radius(len(data)),
        simultaneous_upper=float(accuracy.mean()+radius(len(data))))
    return result,data


def run(ex,out):
    sig=fingerprints(FILES)
    bank,receipt=a.fk.load_bank(Path(ex)/'08_参数恢复/线性载荷')
    require(receipt==a.recovery.verify()['bank'],'Source')
    x=PLAN['continuous'][0]
    require(x in main.PLAN['additional']['sigma'] and
            abs(np.prod(PLAN['continuous'])-np.prod(PLAN['anchor']))<1e-16,'Analytical point')
    key=main.solo.point('sigma',x)
    bank[key],check=a.fk.solve_one(key)
    _,probe=whitened(bank,PLAN['continuous'])
    summary=dict(archive=receipt['kernels'],continuous=probe,
                 linear=float(check['linear']),portfolio=float(check['portfolio']),grid=[])
    rows=[]
    for i,right in enumerate(PLAN['grid']):
        require(right[0] in fs.PLAN['sigma'] and right[1] in fs.PLAN['nuisance_grid']['lambda'],
                'Outside grid')
        h,z=whitened(bank,right)
        value,data=simulate(h,i)
        summary['grid'].append(dict(**z,**value))
        rows.extend(data)
        print(i,value['posterior'],value['simultaneous_upper'],flush=True)
    rec=dict(scope=PLAN,sha256_lf=sig,summary=summary)
    validate(rec)
    return finish(private_directory(out),rec,{'draws.csv':rows})


def validate(rec):
    check_hashes(rec,FILES)
    prior=a.validate(read(a.OUT))
    s=rec['summary']
    require(rec['scope']==PLAN and s['archive']==prior['archive'] and
            s['linear']<a.fk.LIMITS['linear'] and s['portfolio']<a.fk.LIMITS['portfolio'],'Probe')
    for x,candidate in zip([s['continuous'],*s['grid']],[PLAN['continuous'],*PLAN['grid']],strict=True):
        require(x['right']==candidate and x['below_80']==(x['jensen']<.8),'Candidate')
        close(x['d2'],sum(x['parts'].values()),1e-11)
        close(x['jensen'],ndtr(sqrt(x['d2'])/2),1e-12)
    for x in s['grid']:
        require(x['n']==len(PLAN['seeds'])*PLAN['per_seed'] and
                len(set(x['hidden_zero_based']))==PLAN['hidden']==fs.SHOCKS-x['revealed']
                and x['max_direct_error']<1e-10 and .5<=x['posterior']<=1
                and x['mixture_count']==2**PLAN['hidden'],'Numerical oracle')
        close(x['radius'],radius(x['n']),1e-12)
        close(x['simultaneous_upper'],x['posterior']+x['radius'],1e-12)
    close(s['grid'][1]['d2'],prior['panels']['status']['pairs'][0]['d2'],1e-11)
    return s


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--ex',type=Path)
    cli.add_argument('--out',type=Path)
    x=cli.parse_args()
    require(bool(x.ex)==bool(x.out),'Use both directories')
    rec=run(x.ex,x.out) if x.ex else read(OUT)
    s=validate(rec)
    if x.ex and OUT.exists():
        require(read(OUT)==rec,'Different result, preserve for inspection')
    print(s['continuous']['jensen'],[item['simultaneous_upper'] for item in s['grid']])
