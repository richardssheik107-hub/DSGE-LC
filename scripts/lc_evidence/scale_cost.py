"""How much variation in the cost proxy lies outside the fixed E02 state law?"""
import argparse
from itertools import product
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import Bounds,LinearConstraint,linprog,milp

from model.dsge.parameters import Parameters
from . import equation_map as em
from .record import (HERE,ROOT,VERIFY,check_hashes,close,fingerprints,finish,months,
                     private_directory,read,require,rows)

SCOPE=HERE/'scale_scope.json'
PLAN=read(SCOPE)
OUT=VERIFY/'lc_evidence_scale_cost_20261219.json'
FILES=[*em.FILES,em.OUT,ROOT/'model/dsge/parameters.py',SCOPE,Path(__file__).resolve()]
TOL=PLAN['tol']


def panel(base):
    parent=em.validate(read(em.OUT))
    name='联合观察.csv'
    data=rows(base/'第一阶段_产业依据与方程检验/研究复核/第一阶段交付_20261217'/name,
              parent['private_panels'][name])
    require([r['month'] for r in data]==months('2022-11','2025-09'),'Dates')
    return data


def law():
    p=Parameters()
    i=p.shock_names.index('z_m')
    rho=p.shock_persistence[i]
    scale=p.shock_scales[i]
    require((rho,scale)==(.75,.01),'Synthetic input scale')
    return rho,scale,scale/(1-rho)


def prep(panel,key):
    labels=[r['month'] for r in panel]
    target=np.full(len(labels),np.nan)
    for i,r in enumerate(panel):
        if not r['real_cost']:
            continue
        ore=float(r['ore'])/float(r['cpi'])
        total=float(r['real_cost'])
        require(total>ore>0,'Positive subset costs')
        target[i]=np.log({'basket':total,'ore':ore,'other':total-ore}[key])
    p=np.log([float(r['monthly_spot'])/float(r['cpi']) for r in panel])
    return labels,target,p


def matrix(y,p,lens,omit=None):
    n=len(p)
    require(lens in PLAN['lenses'] and len(y)==n and n>=4 and np.isfinite(p).all(),'Design')
    keep=np.isfinite(y)
    if lens!='fixed_full':
        keep[:3]=False
    if omit is not None:
        keep[omit]=False
    idx=np.flatnonzero(keep)
    trend=lens in ('trend','trend_mix')
    mix=lens in ('spot_mix','trend_mix')
    rho,sig,cap=law()
    # First state free anywhere in its invariant interval, then n-1 binary signs.
    # z = propagation @ [z0, b1, ..., bT] + bias. b in {0,1}.
    lag=np.subtract.outer(np.arange(n),np.arange(n))
    trans=rho**np.maximum(lag,0)*(lag>=0)
    trans[:,1:]*=2*sig
    bias=-.5*trans[:,1:].sum(axis=1)
    design=np.column_stack([trans[idx],np.ones(len(idx)),idx-np.mean(idx),
                            p[idx[:,None]-np.arange(4)]-p.mean() if mix else np.zeros((len(idx),4))])
    center=y[idx].mean()
    rhs=y[idx]-center-bias[idx]
    A=np.zeros((len(idx)*2+1,n+7))
    A[:-1,:-1]=np.vstack([design,-design])
    A[:-1,-1]=-1
    A[-1,-5:-1]=1
    b=np.r_[rhs,-rhs,1.]
    lo=np.r_[-cap,np.zeros(n-1),-np.inf,-np.inf if trend else 0.,np.zeros(5)]
    hi=np.r_[cap,np.ones(n-1),np.inf,np.inf if trend else 0.,np.ones(4)*int(mix),np.inf]
    cost=np.eye(1,n+7,n+6)[0]
    return A,b,lo,hi,cost,idx,center


def envelope(y,p,lens,omit=None,binary=False):
    A,b,lo,hi,c,idx,center=matrix(y,p,lens,omit)
    n=len(y)
    opts={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9}
    r=linprog(c,A_ub=A,b_ub=b,bounds=list(zip(lo,hi)),method='highs',options=opts)
    require(r.success,'LP')
    mult=r.ineqlin.marginals
    lower,upper=r.lower.marginals,r.upper.marginals
    dual=mult@b+lower@np.where(np.isfinite(lo),lo,0.)+upper@np.where(np.isfinite(hi),hi,0.)
    gap=max(max(A@r.x-b),max(lo-r.x),max(r.x-hi),max(mult),max(upper),max(-lower),
            max(abs(c-A.T@mult-lower-upper)),abs(dual-r.fun),
            max(abs(lower[~np.isfinite(lo)])),max(abs(upper[~np.isfinite(hi)])))
    require(gap<TOL,'LP dual or feasibility')
    report=dict(n=len(idx),floor=float(r.fun),lp_gap=float(gap))
    if not binary:
        return report,None
    integer=np.zeros(len(c))
    integer[1:n]=1
    # SciPy forwards this solver-specific feasibility tolerance to HiGHS.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options.*mip_feasibility_tolerance',
                                category=RuntimeWarning)
        v=milp(c,integrality=integer,bounds=Bounds(lo,hi),constraints=LinearConstraint(A,-np.inf,b),
               options={'mip_rel_gap':1e-8,'time_limit':45.,'mip_feasibility_tolerance':1e-9})
    require(v.x is not None and v.status in (0,1),'Binary witness unavailable')
    x=v.x
    require(max(max(A@x-b),max(lo-x),max(x-hi),max(abs(x[1:n]-np.round(x[1:n]))))<TOL,
            'Binary feasibility')
    rho,sig,cap=law()
    z=np.empty(n)
    z[0]=x[0]
    eps=np.r_[0,2*np.round(x[1:n])-1]
    for t in range(1,n):
        z[t]=rho*z[t-1]+sig*eps[t]
    require(max(abs(z))<=cap+TOL and max(abs(np.diff(z)))<=2*sig+TOL,'Reconstructed shock support')
    history=np.zeros(n)
    if lens in ('spot_mix','trend_mix'):
        for t in idx:
            history[t]=sum(x[n+2+i]*(p[t-i]-p.mean()) for i in range(4))
    fitted=center+x[n]+x[n+1]*(np.arange(n)-idx.mean())+history+z
    err=y-fitted
    delta=float(max(abs(err[idx])))
    close(delta,v.fun,TOL)
    require(delta>=r.fun-TOL and v.mip_dual_bound<=delta+TOL,'Nested programs')
    report.update(ceiling=delta,mip_gap=float(v.mip_gap),mip_lower=float(v.mip_dual_bound),
                  solved=bool(v.success),shock_box=cap,change_limit=2*sig)
    rows=[dict(t=t,included=bool(t in idx),log_proxy=float(y[t]) if np.isfinite(y[t]) else '',
               state=z[t],sign=eps[t] if t else '',indexation=history[t] if t in idx else '',
               trend=x[n+1],model_log=fitted[t] if t in idx else '',error=err[t] if t in idx else '',
               intercept=x[n]+center,weights='|'.join(str(j) for j in x[n+2:n+6])) for t in range(n)]
    return report,rows


def compute(data):
    summary=[]
    paths=[]
    omit=[]
    bounds=[]
    rho,sig,cap=law()
    for key in PLAN['levels']:
        labels,y,p=prep(data,key)
        delta=np.diff(y)
        valid=np.isfinite(delta)
        idx=np.flatnonzero(valid)
        extreme=int(idx[np.argmax(abs(delta[valid]))])
        bounds.append(dict(level=key,n=int(valid.sum()),outside=int((abs(delta)>2*sig+TOL).sum()),
              worst_month=labels[extreme+1],largest=float(max(abs(delta[valid]))),
              necessary=float(max(0.,np.nanmax(y)-np.nanmin(y)-2*cap)/2),
              box=cap,shock=sig,rho=rho))
        for lens in PLAN['lenses']:
            print('Solving',key,lens,flush=True)
            r,seq=envelope(y,p,lens,binary=True)
            for row in seq:
                paths.append(dict(level=key,lens=lens,month=labels[row['t']],**row))
            floors=[]
            for i in matrix(y,p,lens)[5]:
                no,_=envelope(y,p,lens,i)
                require(no['floor']<=r['floor']+TOL,'Omission')
                omit.append(dict(level=key,lens=lens,excluded=labels[i],**no))
                floors.append(no['floor'])
            summary.append(dict(level=key,lens=lens,minimum_omitting_one=min(floors),
                                maximum_omitting_one=max(floors),**r))
    return dict(summary=summary,bounds=bounds,sensitivity=len(omit)),{
        'summary.csv':summary,'paths.csv':paths,'omitted.csv':omit,'bounds.csv':bounds}


def validate(rec):
    check_hashes(rec,FILES)
    m=rec['metrics']
    require(rec['design']==PLAN and not PLAN['empirical_claim'],'Scope')
    require([(r['level'],r['lens']) for r in m['summary']]==list(product(PLAN['levels'],PLAN['lenses'])),
            'All predeclared designs')
    require(m['sensitivity']==sum(x['n'] for x in m['summary']),'All omissions')
    for b in m['bounds']:
        x={r['lens']:r for r in m['summary'] if r['level']==b['level']}
        for r in x.values():
            require(r['lp_gap']<TOL and r['floor']<=r['ceiling']+TOL and
                    r['maximum_omitting_one']<=r['floor']+TOL,'Numerics')
        for metric in ['floor','ceiling']:
            require(x['fixed_full'][metric]+TOL>=b['necessary'],'Analytic lower bound')
            if metric=='floor' or all(v['solved'] for v in x.values()):
                for middle in ['trend','spot_mix']:
                    seq=[x[name][metric] for name in ('fixed_full','fixed_common',middle,'trend_mix')]
                    require(max(np.diff(seq))<=TOL,'Model nesting')
    return m


def run(base,out):
    sig=fingerprints(FILES)
    m,tab=compute(panel(base))
    rec=dict(sha256_lf=sig,metrics=m,design=PLAN)
    validate(rec)
    return finish(private_directory(out),rec,tab)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path)
    p.add_argument('--out',type=Path)
    x=p.parse_args()
    require(bool(x.base)==bool(x.out),'Use both directories')
    print(validate(run(x.base,x.out) if x.base else read(OUT))['bounds'])
