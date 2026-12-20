"""Preserve chronology when testing two-date certificates after omitting one monthly change."""
import argparse
from pathlib import Path

import numpy as np

from . import operations_share as cap, price_window as pw
from .record import (VERIFY,check_hashes,close,finish,fingerprints,private_directory,
                     read,require,rows,write_json)

OUT = VERIFY/'lc_evidence_operations_omit_20261220.json'
FILES = list(dict.fromkeys([*cap.FILES,cap.OUT,*pw.FILES,pw.OUT,Path(__file__).resolve()]))


def inputs(base):
    em = pw.ps.po.sp.sc.em
    v = em.validate(read(em.OUT))
    data = rows(base/'第一阶段_产业依据与方程检验/研究复核/第一阶段交付_20261217/月度背景.csv',
                v['private_panels']['月度背景.csv'])
    cpi = pw.rates.cpi()
    require([r['month'] for r in data]==pw.months('2020-01','2025-09'),'Months')
    levels = np.log([[float(r['monthly_spot'])/cpi[r['month']][0],float(r['book_t'])] for r in data])
    return [np.diff(levels[a:b],axis=0) for a,b in [(0,34),(34,69)]]


def gram(a,b,omit):
    def center(x):
        if omit is None:
            return x-x.mean(axis=0)
        y = x-np.delete(x,omit,axis=0).mean(axis=0)
        y[omit] = 0
        return y
    n = len(a)-int(omit is not None)
    x,y = center(a),center(b)
    def dot(i,j):
        return (i*j).reshape(len(i),-1,i.shape[-1]).sum(axis=(0,1))/(n-1)
    z = np.array([dot(x,x),dot(y,y),dot(x,y),dot(x[:-1],x[1:]),dot(y[:-1],y[1:]),
                  dot(x[:-1],y[1:]),dot(y[:-1],x[1:])])
    return np.array([cap.block(col) for col in z.T])


def rebuild(market,ir,lo,hi,k):
    A = gram(market[:,0,None],market[:,1,None],k)[0]
    p,q = np.sqrt(A.diagonal()[:2])
    w = np.tile([p,q],2)
    a,b = cap.grid.lag.g.loads(ir,lo,hi)
    G = gram(a[:,:,:3]/p,b[:,:,:3]/q,k)
    return A/np.outer(w,w),G


def witness(A,G,dual):
    charge = 0.
    account = np.zeros(3)
    for y,j,x in dual:
        z = np.array(x)
        charge += y*(z@A[j]@z)
        account += y*(z@G[j]@z)
    obj = G.trace(axis1=2,axis2=3).mean(axis=0)/4
    require(account.min()>0,'Degenerate witness')
    return float(charge*max(obj/account)*(1+1e-11))


def validate(v):
    check_hashes(v,FILES)
    cap.validate(read(cap.OUT))
    require(len(v['cases'])==36 and sum(r['n'] for r in v['cases'])==36*67,'Leave one')
    for r in v['cases']:
        require(r['upper']>=r['full']-1e-6 and 0<r['same_month']<1.001 and
                r['same_month']+1e-6>=r['full'],'Restriction')
    return v


def run(base,folder,out):
    record = cap.validate(read(cap.OUT))
    inputs_ir = rows(folder/'impulses.csv',read(cap.grid.OUT)['local_sha256']['impulses.csv'])
    data = np.zeros((36,69,4,2))
    for t in inputs_ir:
        data[int(t['case']),int(t['month']),int(t['shock'])] = float(t['p']),float(t['q'])
    market = inputs(base)
    detail,items = [],[]
    for t,ir in zip(record['cases'],data,strict=True):
        i = t['id']
        s = t['results']['both_separate']
        key,A,G = list(cap.panel(t,record['benchmark']))[-1]
        a0,g0 = A.copy(),G.copy()
        for block in (a0,g0):
            block[...,:2,2:] = block[...,2:,:2] = 0
        same = cap.bounds(a0,g0)
        v = []
        for j,(lo,hi) in enumerate([(0,34),(34,69)]):
            a,g = rebuild(market[j],ir,lo,hi,None)
            require(abs(A[j]-a).max()<1e-10 and abs(G[j]-g).max()<1e-12,'Direct products')
            for k in range(hi-lo-1):
                x,y = A.copy(),G.copy()
                x[j],y[j] = rebuild(market[j],ir,lo,hi,k)
                limit = witness(x,y,s['dual'])
                detail.append(dict(case=i,period=j,omit=k,ceiling=limit,observed=x[j,0,1]))
                v.append(limit)
        items.append(dict(id=i,n=len(v),upper=max(v),lower_envelope=min(v),
                          full=s['hi'],same_month=same['hi']))
    rec = validate(dict(sha256_lf=fingerprints(FILES),cases=items))
    return finish(private_directory(out),rec,{'leave.csv':detail})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('base','folder','out'):
        cli.add_argument('--'+key,type=Path)
    cli.add_argument('--publish',action='store_true')
    opt = vars(cli.parse_args())
    publish = opt.pop('publish')
    if any(opt.values()):
        require(all(opt.values()),'Full inputs')
        rec = run(**opt)
        if publish:
            write_json(OUT,rec)
    else:
        require(not publish,'Full rerun needed')
        rec = validate(read(OUT))
    print([max(t[k] for t in rec['cases']) for k in ('upper','same_month')])
