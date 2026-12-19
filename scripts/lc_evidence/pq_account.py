"""Add up each log-growth covariance from the inventory-free equilibrium histories."""
import argparse
from pathlib import Path

import numpy as np

from . import pq_replay as r,pq_routes as t
from .record import (VERIFY,read,require,close,digest,check_hashes,fingerprints,finish,private_directory)

FILES=list(dict.fromkeys([*t.FILES,r.OUT,t.OUT,Path(__file__).resolve()]))
OUT=VERIFY/'lc_evidence_pq_account_20261219.json'


def pieces(x,y,slopes,contrasts,eps):
    # Arrays (paths, changes, ...). Every term is in the same covariance units.
    p=x-x.mean(axis=1,keepdims=True)
    q=y-y.mean(axis=1,keepdims=True)
    df=x.shape[1]-1
    denom=np.sum(q*q,axis=1)/df
    target=np.sum(p*q,axis=1)/df
    result=[]
    def collect(block,items):
        total=sum(items.values())
        require(np.max(abs(total-target))<eps,'Components do not add up '+block)
        for k,v in items.items():
            w=v.mean()/denom.mean()
            err=np.std(v-w*denom,ddof=1)/np.sqrt(len(v))/denom.mean()
            result.append(dict(block=block,name=k,cov=float(v.mean()),ratio=float(w),mc_se=float(err)))
    raw={name:(q*slopes[:,:,j]).sum(axis=1)/df for j,name in enumerate(r.TERMS)}
    raw['equation_roundoff']=target-sum(raw.values())
    collect('E09',raw)
    cross=np.prod(contrasts,axis=-1)
    # E[delta p delta q | state_t] from all orthogonal coefficients. Realized
    # path means are subtracted just once at the very end.
    parts={key:cross[:,:,j].sum(axis=1)/df for j,key in enumerate(['forecast_product',*r.NAMES[:4]])}
    parts['all_interactions']=cross[:,:,5:].sum(axis=(1,2))/df
    parts['realization']=np.sum(x*y-cross.sum(axis=2),axis=1)/df
    parts['centering']=-x.shape[1]*x.mean(axis=1)*y.mean(axis=1)/df
    collect('law',parts)
    ratio=target.mean()/denom.mean()
    draws=t.corr(x,y)
    met=dict(n=len(x),changes=x.shape[1],median=float(np.median(draws)),
             mean_corr=float(draws.mean()),positive=int(sum(draws>0)),pooled=float(ratio),
             se=float(np.std(target-ratio*denom,ddof=1)/np.sqrt(len(x))/denom.mean()))
    return met,result,np.column_stack([target,denom,draws])


def chart(values,coeff,lo,hi):
    y=values[:,lo:hi]
    p,q=y[:,:,0],y[:,:,1]
    x=np.diff(np.log(p),axis=1)
    h=np.diff(np.log(q),axis=1)
    slopes=np.diff(y[:,:,5:],axis=1)/t.meanlog(p.T).T[:,:,None]
    error=float(np.max(abs(x-slopes.sum(axis=2))))
    require(error<5.e-8,'Log decomposition')
    z,table,draw=pieces(x,h,slopes,coeff[:,lo:hi-1],1.e-14)
    z['max_dlog_error']=error
    # Distinct sides of E25, not an extra cost term.
    lag=np.diff(y[:,:,3],axis=1)/t.meanlog(q.T).T
    flexible=np.diff(y[:,:,4],axis=1)/t.meanlog(q.T).T
    require(np.max(abs(lag+flexible-h))<1.e-12,'Quantity split')
    p0=x-x.mean(axis=1,keepdims=True)
    for name,y0 in [('predetermined',lag),('flexible',flexible)]:
        cov=(p0*y0).sum(axis=1)/(x.shape[1]-1)
        v=cov.mean()/draw[:,1].mean()
        se=np.std(cov-v*draw[:,1],ddof=1)/np.sqrt(len(x))/draw[:,1].mean()
        table.append(dict(block='E25',name=name,cov=float(cov.mean()),ratio=float(v),mc_se=float(se)))
    return z,table,draw


def run(source,out):
    sig=fingerprints(FILES)
    proof=r.validate(read(r.OUT))
    require(proof==read(source/'audit.json') and digest(source/'continuation.npz')==proof['archive'] and
            digest(source/'blocks.json')==proof['details'],'Replayed paths')
    with np.load(source/'continuation.npz',allow_pickle=False) as f:
        v=f['values']
        h=f['walsh']
        require(list(f['names'])==r.VARS and list(f['labels'])==r.NAMES and v.shape==(2048,69,10)
                and h.shape==(2048,69,16,2) and np.isfinite(h).all() and np.isfinite(v).all(),'Complete archive')
    totals={}
    table=[]
    ratios=[]
    for k,(lo,hi) in r.PLAN['periods'].items():
        met,rows,raw=chart(v,h,lo,hi)
        totals[k]=met
        table.extend(dict(window=k,**x) for x in rows)
        ratios.extend(dict(window=k,path=i,cov=a,var=b,rho=c) for i,(a,b,c) in enumerate(raw))
    result=dict(sha256_lf=sig,summary=dict(totals=totals,rows=table,continuations=2048*69*16))
    validate(result)
    return finish(private_directory(out),result,{'decomposition.csv':table,'path_moments.csv':ratios})


def validate(v):
    check_hashes(v,FILES)
    s=v['summary']
    require(len(s['rows'])==48 and s['continuations']==2260992,'Archive count')
    for name,summary in s['totals'].items():
        if name in ('tail','front'):
            archived=next(row['median'] for row in read(r.po.sp.OUT)['summary']['metrics']
              if row['variable']=='real_price_national' and row['metric']=='correlation' and row['start']==name)
            close(summary['median'],archived,1.e-11)
        for block in ('E09','law','E25'):
            close(sum(x['ratio'] for x in s['rows'] if x['block']==block and x['window']==name),
                  summary['pooled'],1.e-10)
    return s


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('source','out'):
        cli.add_argument('--'+k,type=Path)
    a=cli.parse_args()
    require(bool(a.source)==bool(a.out),'Use both paths')
    print(validate(run(a.source,a.out) if a.source else read(OUT))['totals'])
