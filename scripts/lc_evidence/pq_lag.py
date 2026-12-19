"""Joint covariance and lead-lag compatibility certificates, on fixed linear loadings."""
import argparse
from pathlib import Path
from itertools import product

import numpy as np
from scipy.optimize import linprog

from . import pq_grid as g,pq_routes as t
from .record import HERE,VERIFY,check_hashes,close,finish,fingerprints,private_directory,read,require

SPEC=HERE/'pq_lag.json'
PLAN=read(SPEC)
OUT=VERIFY/'lc_evidence_pq_lag_20261219.json'
FILES=list(dict.fromkeys([*g.FILES,g.OUT,*t.FILES,t.OUT,SPEC,Path(__file__).resolve()]))


def forms(x,y):
    n=len(x)
    def centered(a):
        return (a-a.mean(axis=0)).reshape(n,-1,a.shape[-1])
    u,v=centered(x),centered(y)
    def dot(a,b):
        mat=np.einsum('ntj,ntk->jk',a,b)/(n-1)
        return (mat+mat.T)/2
    return np.array([dot(u,u),dot(v,v),dot(u,v),dot(u[:-1],u[1:]),dot(v[:-1],v[1:]),
                     dot(u[:-1],v[1:]),dot(v[:-1],u[1:])])


def solve(a,target,mode):
    n,dim,_=a.shape
    require(dim==3 and np.min(np.linalg.eigvalsh(a[1]))>0,'Positive quantity metric')
    signs=np.array([[1,*z] for z in product([-1.,1.],repeat=2)])
    directions=signs if mode=='signs' else np.eye(dim)
    if mode=='free':
        directions=np.vstack([directions,signs])
    scale=np.trace(a[1])/3
    b=a/scale
    for step in range(PLAN['cap']):
        # Minimize infinity norm over a cone of projections vv'.
        h=np.einsum('nji,ki,kj->nk',b,directions,directions)
        d=h.shape[1]
        f=linprog(np.r_[np.zeros(d),1.],A_ub=np.column_stack([np.vstack([h,-h]),-np.ones(2*n)]),
                  b_ub=np.r_[target,-target],method='highs',
                  options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
        require(f.success,'Primal cone LP '+str(f.message))
        weights=f.x[:-1]
        cov=directions.T@(directions*weights[:,None])/scale
        y=np.einsum('nij,ij->n',a,cov)
        upper=float(max(abs(y-target)))
        close(upper,f.fun,1.e-7)
        dual=f.ineqlin.marginals[:n]-f.ineqlin.marginals[n:]
        require(abs(dual).sum()<1.000001 and np.linalg.eigvalsh(cov).min()>-1.e-6,'Dual or primal')
        if mode=='free':
            val,vec=np.linalg.eigh(np.einsum('n,nij->ij',dual,b))
            err=val[-1]/np.min(np.linalg.eigvalsh(b[1]))
        else:
            err=max((dual@h)/h[1])
        # Recheck feasible dual after shaving off the quantity variance direction.
        dual[1]-=max(0.,err)+2.e-12
        dual/=max(1.,abs(dual).sum())
        if mode=='free':
            require(np.linalg.eigvalsh(np.einsum('n,nij->ij',dual,b))[-1]<=1.e-10,'PSD separating direction')
        else:
            require(max(dual@h)<=1.e-10,'Discrete separating direction')
        lower=max(0.,float(dual@target))
        require(lower<=upper+1.e-7,'Weak duality')
        if upper-lower<=PLAN['tol']:
            return dict(lo_bound=lower,hi=upper,steps=step+1,weights=cov.tolist(),support=dual.tolist(),
                        fitted=y.tolist(),active=int(np.argmax(abs(y-target))))
        require(mode=='free','Finite cone did not close')
        directions=np.vstack([directions,vec[:,-1]])
    raise ValueError('Unclosed PSD bound')


def run(base,out):
    sig=fingerprints(FILES)
    src=g.validate(read(g.OUT))
    observed=t.validate(read(t.OUT))['primary']
    data=g.r.po.sp.sc.panel(base)
    p,q=np.diff(np.log([[float(row['monthly_spot'])/float(row['cpi']),float(row['book_t'])] for row in data]),axis=0).T
    s,u=p.std(ddof=1),q.std(ddof=1)
    target=forms((p/s)[:,None],(q/u)[:,None])[:,0,0]
    close(target[2],observed['corr'],1.e-11)
    table=[]
    ordinary=[]
    cert=[]
    for chk in src['checks']:
        adj,nu=chk['adj'],chk['nu']
        h,_=g.impulses(adj,nu)
        for lo,hi in g.GRID['dates'][:2]:
            a,b=g.loads(h,lo,hi)
            z=forms(a[:,:,:3]/s,b[:,:,:3]/u)
            sample=dict(adj=adj,nu=nu,lo=lo)
            pred=z.trace(axis1=1,axis2=2)
            sc=np.sqrt(pred[0]*pred[1])
            line=dict(**sample,rho=pred[2]/sc,lag_p=pred[3]/pred[0],lag_q=pred[4]/pred[1],
                      p_leads=pred[5]/sc,q_leads=pred[6]/sc)
            close(line['rho'],next(r['rho'] for r in src['rows'] if
                   r['adj']==adj and r['nu']==nu and r['lo']==lo and r['hi']==hi),1.e-10)
            ordinary.append(line)
            for n in [3,7]:
                for mode in ('independent','signs','free'):
                    fit=solve(z[:n],target[:n],mode)
                    for x in (fit['lo_bound'],fit['hi']):
                        require(0<=x<=1.000001,'Error bound')
                    table.append(dict(**sample,n=n,mode=mode,**fit))
                    cert.append(dict(**sample,n=n,mode=mode,gram=z[:n].tolist(),**fit))
    report=dict(target=target.tolist(),ordinary=ordinary,
                distances=[{k:x[k] for k in ['adj','nu','lo','n','mode','hi','steps','active']}|
                           {'lower':x['lo_bound']} for x in table])
    v=dict(plan=PLAN,sha256_lf=sig,summary=report)
    validate(v)
    return finish(private_directory(out),v,{'bounds.csv':table,'certificates.csv':cert,'lags.csv':ordinary})


def validate(v):
    check_hashes(v,FILES)
    z=v['summary']
    require(v['plan']==PLAN and len(z['ordinary'])==36 and len(z['distances'])==216,'Complete tests')
    close(z['target'][0],1.,1.e-12)
    close(z['target'][1],1.,1.e-12)
    for x in z['distances']:
        require(-1.e-7<=x['hi']-x['lower']<=PLAN['tol'],'Certification error')
    return z


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path)
    p.add_argument('--out',type=Path)
    x=p.parse_args()
    require(bool(x.base)==bool(x.out),'Use both paths')
    print(validate(run(x.base,x.out) if x.base else read(OUT))['target'])
