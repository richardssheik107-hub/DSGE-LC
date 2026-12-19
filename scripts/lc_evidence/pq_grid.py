"""Conditional price/output covariance geometry and re-solved local supply sensitivities."""
import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from . import pq_replay as r
from .record import (HERE,VERIFY,read,require,close,check_hashes,fingerprints,finish,private_directory)

k=r.po.solo.kernels
SPEC=HERE/'pq_grid.json'
GRID=read(SPEC)
OUT=VERIFY/'lc_evidence_pq_grid_20261219.json'
FILES=[*r.FILES,SPEC,Path(__file__).resolve()]


def impulses(adj,nu):
    p=replace(k.REFERENCE,adjustment_q=adj,nu_q=nu)
    m=k.LocalProjection(p)
    result=k.select_portfolio(m)
    s=result['solution']
    roots=np.asarray(s['closed_eigenvalues'])
    chk=dict(neutral=int((abs(roots-1)<k.LIMITS['neutral']).sum()),
             root=float(np.max(abs(roots))),linear=s['linear_equation_max_residual'],
             portfolio=result['portfolio_scaled_residual'],success=bool(result['portfolio_solver_success']),
             collateral=float(result['zero_risk_anchor_collateral_slack']))
    require(chk['root']<k.LIMITS['maximum_root'] and chk['neutral']==3 and
            chk['linear']<k.LIMITS['linear'] and chk['portfolio']<k.LIMITS['portfolio'] and
            chk['collateral']>0 and m.anchor['audit']['passed'],'Local admissibility')
    t=GRID['T']
    h=np.full((t,4,3),np.nan)
    for y in k.linear_irfs(m,s,t-1)['rows']:
        j=p.shock_names.index(y['shock'])
        h[y['month'],j]=[y[name+'_percent']/100 for name in ('P','Q','F')]
    require(np.isfinite(h).all() and np.max(np.abs(h[:,3]))<1e-10,'Inactive fourth shock')
    return h,chk


def loads(h,lo,hi):
    n=len(h)
    z=np.zeros((n,n,*h.shape[1:]))
    for j in range(n):
        z[j,:j+1]=h[j::-1]
    return [np.diff(z[lo:hi,:hi,:,j],axis=0) for j in (0,1)]


def gram(a,b):
    n=len(a)
    x=(a-a.mean(axis=0)).reshape(-1,a.shape[-1])
    y=(b-b.mean(axis=0)).reshape(-1,a.shape[-1])
    return (x.T@y+y.T@x)/(2*(n-1))


def geometry(a,b,target):
    p=gram(a,a)
    q=gram(b,b)
    c=gram(a,b)
    t=target
    require(np.min(np.linalg.eigvalsh(q))>0,'Output metric')
    val,vec=eigh(c,q)
    v=vec[:,-1]
    close(v@c@v/(v@q@v),val[-1],1e-11)
    require(np.linalg.eigvalsh(val[-1]*q-c).min()>-1e-14,'PSD certificate')
    # Symmetric two-point laws: any law with sign flips paired is a mixture of these.
    arms=np.array([[1,*s] for s in product([-1.,1.],repeat=a.shape[-1]-1)])
    corner=[float(x@c@x/(x@q@x)) for x in arms]
    w=np.diag(c)/np.diag(q)
    # Necessary pairwise correlation for a covariance matrix to attain target.
    # Off-diagonals bounded by r*sqrt(d_i*d_j), d_i nonnegative.
    h=c-t*q
    rmin=None
    sharp=False
    if np.max(np.diag(h))<0:
        d=np.sqrt(-np.diag(h))
        signs=np.sign(h)
        np.fill_diagonal(signs,0.)
        s0=abs(h)/(d[:,None]*d[None,:])
        np.fill_diagonal(s0,0.)
        lam=float(np.linalg.eigvalsh(s0)[-1])
        if lam>1e-14:
            rmin=1/lam
            tight=np.eye(len(q))+rmin*signs
            sharp=bool(np.linalg.eigvalsh(tight).min()>=-1e-12)
            if sharp:
                u=np.abs(np.linalg.eigh(s0)[1][:,-1])/d
                cov=tight*(u[:,None]*u)
                close(np.sum(c*cov)/np.sum(q*cov),t,1e-10)
    s=q.trace()
    # Independent variance tilt of demand holding the remaining shocks fixed.
    crit=(c[0,0]-c.trace())/c[0,0] if c[0,0]>0 else None
    return dict(R=float(c.trace()/s),rho=float(c.trace()/np.sqrt(s*p.trace())),
                sd_price=float(np.sqrt(p.trace())),sd_quantity=float(np.sqrt(s)),
                d_term=float(c[0,0]/s),m_term=float(c[1,1]/s),j_term=float(c[2,2]/s),
                d_alone=float(w[0]),m_alone=float(w[1]),j_alone=float(w[2]),
                iid_limit=float(w.max()),sign_limit=max(corner),psd_limit=float(val[-1]),
                r_needed=rmin,sharp=sharp,demand_scale=float(crit**.5) if crit is not None and crit>0 else None)


def solve(base,out):
    sig=fingerprints(FILES)
    expected=r.po.validate(read(r.po.OUT))
    target=expected['target']['cov']/expected['target']['vq']
    a0,b0,_,_=r.po.responses(base)
    diag=[]
    fails=[]
    checks=[]
    for adj,nu in product(GRID['adjustment'],GRID['curvature']):
        try:
            h,check=impulses(adj,nu)
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as ex:
            fails.append(dict(adj=adj,nu=nu,error=type(ex).__name__,reason=str(ex)[:180]))
            continue
        checks.append(dict(adj=adj,nu=nu,**check))
        for lo,hi in GRID['dates']:
            a,b=loads(h,lo,hi)
            if adj==k.REFERENCE.adjustment_q and nu==k.REFERENCE.nu_q and hi==35:
                require(max(np.max(abs(a.reshape(a0.shape)-a0)),np.max(abs(b.reshape(b0.shape)-b0)))<1e-10,
                        'Independent archived loading mismatch')
            row=geometry(a[:,:,:3],b[:,:,:3],target)
            diag.append(dict(adj=adj,nu=nu,lo=lo,hi=hi,**row))
    baseline=[x for x in diag if x['adj']==.15 and x['nu']==2]
    for row in baseline:
        if row['hi']==35:
            close(row['iid_limit'],max(v['cov']/v['vq'] for v in expected['components'].values() if v),1e-10)
    z=dict(grid=GRID,target=target,solved=len(checks),failures=fails,checks=checks,base=baseline,
           scope='35-month observed threshold only. Full-length rows report loadings, not a full-calendar test.',
           rows=diag)
    rec=dict(sha256_lf=sig,summary=z)
    validate(rec)
    return finish(private_directory(out),rec,{'grid.csv':diag,'audit_points.csv':checks})


def validate(v):
    check_hashes(v,FILES)
    z=v['summary']
    require(z['grid']==GRID and z['solved']+len(z['failures'])==18 and len(z['base'])==3 and
            len(z['rows'])==3*z['solved'] and len(z['checks'])==z['solved'],'Grid coverage')
    for x in z['rows']:
        close(x['d_term']+x['m_term']+x['j_term'],x['R'],1e-11)
        require(max(x['iid_limit'],x['sign_limit'])<=x['psd_limit']+1e-10,'Bound')
    return z


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    require(bool(a.base)==bool(a.out),'Use both paths')
    v=solve(a.base,a.out) if a.base else read(OUT)
    print(validate(v)['base'][0])
