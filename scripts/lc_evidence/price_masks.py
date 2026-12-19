"""Recompute separate first-order ratios on each exact subset of the 34 changes."""
import argparse
from pathlib import Path

import numpy as np

from . import price_window as window
from .record import (VERIFY,read,close,require,rows,check_hashes,
                     fingerprints,private_directory,finish)

ps=window.ps
po=ps.po
FILES=[*window.FILES,window.OUT,Path(__file__).resolve()]
OUT=VERIFY/'lc_evidence_price_masks_20261219.json'


def ratios(p,q,keep):
    a=p[keep]
    b=q[keep]
    scores=[]
    for i in range(3):
        x=a[:,i::4]
        y=b[:,i::4]
        u=po.moment(x,y)/po.moment(y,y)
        # Independent trace sums; innovations before the omitted months remain in the state.
        v=(np.trace(x@y.T)-(x@y.T).mean()*len(x))/(np.trace(y@y.T)-(y@y.T).mean()*len(y))
        close(u,v,1e-12)
        scores.append(u)
    return max(scores)


def compute(base,prior):
    window.validate(read(window.OUT))
    target=ps.validate(read(ps.OUT))
    data=po.sp.sc.panel(base)
    dates=[r['month'] for r in data]
    maskset=rows(prior/'removed.csv',read(po.OUT)['local_sha256']['removed.csv'])
    p,q,_,_=po.responses(base)
    i=np.arange(len(p))
    observed=np.diff(np.array([[np.log(float(r['monthly_spot'])/float(r['cpi'])),
                               np.log(float(r['book_t']))] for r in data]),axis=0)
    tests=[]
    for r in maskset:
        lo=dates.index(r['start'])
        hi=dates.index(r['end'])
        lower=lo-1
        upper=hi if r['kind']=='level' else hi-1
        keep=(i<lower)|(i>upper)
        x,y=observed[keep].T
        score=np.dot(x-x.mean(),y-y.mean())/np.dot(y-y.mean(),y-y.mean())
        close(score,float(r['corr'])/float(r['ratio'])**.5,1e-12)
        tests.append(dict(kind=r['kind'],start=r['start'],end=r['end'],n=int(sum(keep)),
                          observed=float(score),upper=ratios(p,q,keep)))
    more=[]
    for name,k in [('all',i>=0),('first17',i<17),('last17',i>=17),
                   ('ex_february',np.array([not m.endswith('-02') for m in dates[1:]]))]:
        more.append(dict(name=name,n=int(k.sum()),observed=target['variants'][name],upper=ratios(p,q,k)))
    m=dict(n=len(tests),lowest=min(tests,key=lambda r:r['observed']),
           min_bound=min(r['upper'] for r in tests),max_bound=max(r['upper'] for r in tests),
           above=sum(r['observed']>r['upper'] for r in tests),more=more,
           minimum_difference=min(r['observed']-r['upper'] for r in tests),
           note='n-1 is a denominator convention only, not an unbiasedness claim for time series.')
    return m,{'matched.csv':tests,'segments.csv':more}


def validate(r):
    check_hashes(r,FILES)
    m=r['summary']
    require(m['n']==130 and 0<=m['above']<=130 and len(m['more'])==4,'Calendar checks')
    close(m['more'][0]['upper'],ps.validate(read(ps.OUT))['maximum'],1e-12)
    return m


def run(base,prior,out):
    sig=fingerprints(FILES)
    m,t=compute(base,prior)
    rec=dict(summary=m,sha256_lf=sig)
    validate(rec)
    return finish(private_directory(out),rec,t)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['base','prior','out']:
        p.add_argument('--'+k,type=Path)
    x=p.parse_args()
    require(bool(x.base)==bool(x.prior)==bool(x.out),'Use all paths')
    print(validate(run(x.base,x.prior,x.out) if x.base else read(OUT)))
