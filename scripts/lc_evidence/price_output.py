"""How does real price/quantity co-movement compare to fixed first-order loadings?"""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog,nnls

from . import scale_paths as sp,solo_recovery as solo
from .record import (HERE,VERIFY,check_hashes,close,digest,fingerprints,finish,
                     private_directory,read,require)

SPEC=HERE/'price_output_scope.json'
PLAN=read(SPEC)
TOL=PLAN['tol']
FILES=list(dict.fromkeys([*sp.FILES,*solo.FILES,sp.OUT,SPEC,Path(__file__).resolve()]))
OUT=VERIFY/'lc_evidence_price_output_20261219.json'


def center(x):
    return x-x.mean(axis=0)


def moment(x,y):
    return float((center(x)*center(y)).sum()/(len(x)-1))


def shape(p,q,b):
    s=moment(p,p)
    u=moment(q,q)
    t=moment(b,b)
    v=moment(p,q)
    require(min(s,u,t)>=0,'Variances')
    if s<1e-25:
        require(max(u,t)<1e-25,'Pure volume or basis direction not supported')
        return None
    return dict(vp=s,vq=u,vb=t,cov=v,slope=v/s,relative_q=u/s,
                relative_b=t/s,corr=v/(s*u)**.5 if u else None)


def coordinates(f):
    return [f[k] for k in ('slope','relative_q','relative_b')]


def relax(v,target,dimensions):
    """Nonnegative mixture checks. The units of each weight are price variance fractions."""
    a=np.vstack((np.ones(len(v)),np.array([coordinates(x)[:dimensions] for x in v]).T))
    b=np.r_[1.,coordinates(target)[:dimensions]]
    def nonnegative(matrix):
        x,_=nnls(matrix,b)
        residual=b-matrix@x
        gap=float(np.linalg.norm(residual))
        if gap>TOL:
            # Projecting b on a cone supplies a separating functional for the infeasible case.
            witness=residual/gap
            require(max(witness@matrix)<TOL and witness@b>TOL,'No separating direction')
            return False, gap, list(witness)
        require(min(x)>=0 and max(abs(matrix@x-b))<=TOL,'Nonnegative synthesis')
        return True,gap,None
    inside,gap,sep=nonnegative(a)
    # Give the comparison independent price-only, quantity-only and optionally basis-only variances.
    extra=np.delete(np.eye(len(b)),1,axis=1)
    matrix=np.column_stack([a,extra])
    loose,_,_=nonnegative(matrix)
    answer=None
    if loose:
        c=np.zeros(matrix.shape[1])
        c[len(v)]=1.
        r=linprog(c,A_eq=matrix,b_eq=b,method='highs')
        require(r.success and max(abs(matrix@r.x-b))<TOL and min(r.x)>=-TOL
                and max(r.eqlin.marginals@matrix-c)<TOL and abs(r.eqlin.marginals@b-r.fun)<TOL,
                'Price-only relaxation')
        answer=float(r.fun)
    return dict(dimensions=dimensions,inside=inside,distance=gap,
                separator=sep,extra_possible=loose,minimum_price_only=answer)


def responses(base):
    folder=base/'第一阶段_产业依据与方程检验/研究复核/实证准备_20261216/08_参数恢复/线性载荷'
    bank,meta=solo.kernels.load_bank(folder)
    require(meta==solo.recovery.verify()['bank'],'Kernel identity')
    a=solo.fs.raw_load(bank[solo.fs.BASE])[:,:,:140]
    return np.diff(a[0],axis=0),np.diff(a[1],axis=0),solo.fs.DATES['B']@a[2],meta['kernels']


def joint(data):
    def value(k):
        return np.log([float(r[k]) if r[k] else np.nan for r in data])
    real=value('monthly_spot')-value('cpi')
    spread=value('settle')-value('spot')
    require(np.array_equal(np.isfinite(spread),solo.fs.DATES['B'].sum(axis=0)>0),'Basis mask')
    p=np.diff(real)
    q=np.diff(value('book_t'))
    m=[r['month'] for r in data][1:]
    release=np.log1p(np.array([float(r['first_mom_pct']) for r in data][1:])/100)
    idx=np.arange(len(q))
    def win(u):
        return np.clip(u,*np.quantile(u,[.1,.9]))
    variants=dict(all=(p,q),first17=(p[:17],q[:17]),last17=(p[17:],q[17:]),
          ex_february=(p[[not t.endswith('-02') for t in m]],q[[not t.endswith('-02') for t in m]]),
          winsor10=(win(p),win(q)),first_release=(p,release),alternate=(p,np.diff(value('case_t'))),
          route=(p,np.diff(value('sc_t'))),nominal=(np.diff(value('monthly_spot')),q))
    require(list(variants)==PLAN['calendars'],'Registered variants')
    def stats(label,x,y):
        mask=np.isfinite(x)&np.isfinite(y)
        u,v=x[mask],y[mask]
        return dict(label=label,n=len(u),corr=float(np.corrcoef(u,v)[0,1]),
                    ratio=float(v.var(ddof=1)/u.var(ddof=1)),
                    same=float(np.mean(np.sign(u)==np.sign(v))))
    comparisons=[stats(k,x,y) for k,(x,y) in variants.items()]
    dropped=[]
    for width in [1,3,6]:
        for i in range(len(q)-width+1):
            keep=(idx<i)|(idx>=i+width)
            dropped.append(dict(kind='transition_'+str(width),start=m[i],end=m[i+width-1],
                                 **stats('omission',p[keep],q[keep])))
    for i,r in enumerate(data):
        keep=(idx!=i)&(idx+1!=i)
        dropped.append(dict(kind='level',start=r['month'],end=r['month'],**stats('omission',p[keep],q[keep])))
    order=[]
    for lag in range(-3,4):
        i=idx[(idx+lag>=0)&(idx+lag<len(q))]
        order.append(dict(lag=lag,**stats('p_t q_t+lag',p[i],q[i+lag])))
    return shape(p,q,spread[np.isfinite(spread)]),comparisons,dropped,order


def empirical_coupling(base,root,a,b,c):
    m,info,index=sp.au.header(base,root,sp.rp.HB)
    checked=sp.au.validate(read(sp.au.OUT))
    require(digest(root/sp.rp.HB/'index.json')==checked['signature'] and
            checked['policy']==info['weights'],'Validated policy and index required')
    lin,nl=[],[]
    for k,g,s,tapes in sp.rp.benchmark():
        if k!='random':
            continue
        hist,_,_=sp.au.read_part(root/sp.rp.HB,index,k,g,s,tapes,[])
        x=sp.au.table(hist)
        z=m.eps[tapes[:,:35]].reshape(len(tapes),-1)
        p,q,f=[np.log(x[field].reshape(len(tapes),69)[:,:35]) for field in ['P','Q','F']]
        lin.append([z@v.T for v in (a,b,c)])
        nl.append([np.diff(p),np.diff(q),(f-p)@solo.fs.DATES['B'].T])
    series=[[np.concatenate(v) for v in zip(*x)] for x in (lin,nl)]
    check={}
    for name,(p,q,basis) in zip(['linear','nonlinear'],series):
        require(p.shape==q.shape==(2048,34) and basis.shape==(2048,21),'History and kernel alignment')
        r=shape(p.T,q.T,basis.T)
        check[name]={k:(v/len(p) if k in ('vp','vq','vb','cov') else v) for k,v in r.items()}
        check[name]['correlation_median']=float(np.median(sp.corr(p,q)))
    exact=shape(a,b,c)
    check['expectation']=exact
    check['error_sd_relative']=[float(np.std(l-h)/np.std(h)) for l,h in zip(*series)]
    saved=sp.validate(read(sp.OUT))['metrics']
    row=next(r for r in saved if r['variable']=='real_price_national' and
             r['metric']=='correlation' and r['start']=='front')
    close(row['median'],check['nonlinear']['correlation_median'],1.e-12)
    return check


def compute(base,root):
    p,q,b,h=responses(base)
    v={}
    for j,k in enumerate(solo.kernels.REFERENCE.shock_names):
        v[k]=shape(p[:,j::4],q[:,j::4],b[:,j::4])
    nonzero={k:z for k,z in v.items() if z is not None}
    exact=shape(p,q,b)
    for key in ('vp','vq','vb','cov'):
        close(sum(z[key] for z in nonzero.values()),exact[key],1.e-15)
    target,comp,omit,lag=joint(sp.sc.panel(base))
    grid=[relax(list(nonzero.values()),target,d) for d in (2,3)]
    ranges={}
    for kind in sorted(set(r['kind'] for r in omit)):
        vals=[r['corr'] for r in omit if r['kind']==kind]
        ranges[kind]=dict(min=min(vals),max=max(vals),n=len(vals),positive=sum(t>0 for t in vals))
    match=empirical_coupling(base,root,p,q,b)
    result=dict(target=target,components=v,compare=comp,leave_out=ranges,lag=lag,
                alternatives=grid,matched=match,kernel=h,estimated=False)
    return result,{'sensitivity.csv':comp,'lags.csv':lag,'removed.csv':omit,'geometry.csv':grid}


def validate(r):
    check_hashes(r,FILES)
    z=r['summary']
    require(not z['estimated'] and r['scope']==PLAN and z['components']['z_kappa'] is None
            and len(z['lag'])==7 and len(z['compare'])==9 and
            sum(x['n'] for x in z['leave_out'].values())==130,'Diagnostics')
    for v in z['alternatives']:
        if not v['inside']:
            d=v['dimensions']
            w=np.array(v['separator'])
            require(w@np.r_[1.,coordinates(z['target'])[:d]]>TOL and all(
                w@np.r_[1.,coordinates(x)[:d]]<TOL for x in z['components'].values() if x),
                'Separation failed')
    return z


def run(base,root,out):
    sig=fingerprints(FILES)
    z,tab=compute(base,root)
    rec=dict(sha256_lf=sig,summary=z,scope=PLAN)
    validate(rec)
    return finish(private_directory(out),rec,tab)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['base','root','out']:
        p.add_argument('--'+k,type=Path)
    x=p.parse_args()
    require(bool(x.base)==bool(x.root)==bool(x.out),'Use all three paths')
    rec=run(x.base,x.root,x.out) if x.base else read(OUT)
    print(validate(rec)['alternatives'])
