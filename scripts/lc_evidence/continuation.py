"""Transient policy by joint projection of the entire decision vector.

The current and all future decisions use the dated map stored for their
date, including a price fixed point in inherited wealth. On and after month
20 the original stationary G6 continuation is used, without re-fitting.
"""
from itertools import combinations_with_replacement as comb
from pathlib import Path

import numpy as np

from . import terminal_census as tc
from .record import require,digest,read,write_json,private_directory,fingerprints

cr,rr=tc.cr,tc.rr
ot,wp=rr.ot,cr.wp
c=ot.c
K=cr.KEEP
FILES=[*tc.FILES,tc.OUT,Path(__file__).resolve()]


def powers(dims):
    return tuple(np.array(list(comb(range(d),i+1)),dtype=int) for i,d in enumerate(dims))


def phi(z,cols):
    out=[np.ones((len(z),1),dtype=z.dtype)]
    for ids in cols:
        block=z[:,ids[:,0]]
        for j in range(1,ids.shape[1]):
            block*=z[:,ids[:,j]]
        out.append(block)
    return np.hstack(out)


def normalized(m,x,ref,price,stationary):
    dx=x-ref
    dx[:,12:14]+=cr.hw.relative_cash(x,ref,price)
    z=dx[:,K]/m.widths[K]
    if stationary:
        ke=x[:,6]+x[:,9:11]@m.p.ramp_weights
        z[:,5]=m.k0*(1.-m.k0/ke)/m.widths[6]
    return z


def sparse_matrix(m,f,ids):
    eng=f.adjusted.__globals__['jets']
    a,b=eng.joined(6)
    ix,iy=a[1][ids],b[1][ids]
    sub,idx=np.unique(np.r_[ix,iy],return_inverse=True)
    return (a[0][sub],idx[:len(ix)],idx[len(ix):],m.prepared[:,ids].T.copy())


def signature(m,f,z,n):
    eng=f.adjusted.__globals__['jets']
    require(np.array_equal(eng.KEEP,K),'State basis')
    extent=np.r_[np.max(abs(z),axis=0),1.]
    level=np.max(abs(m.prepared)*np.r_[np.ones(24),.01,.01][:,None],axis=0)
    ids=eng.js.indices(6)
    score=level*np.prod(extent[ids],axis=1)
    return np.sort(np.argpartition(score,-n)[-n:])


def base(z,b,matrix,price_only=False):
    idx=slice(4,5) if price_only else slice(None)
    if matrix is None:
        r,v,H,C=b
        return v[idx]+z@H[idx].T+(z[:,cr.I]*z[:,cr.J])@C[idx].T
    indices,i,j,A=matrix
    a=np.column_stack((z,np.ones(len(z))))
    block=a[:,indices[:,0]]*a[:,indices[:,1]]*a[:,indices[:,2]]
    return (block[:,i]*block[:,j])@A[:,idx]


def apply(m,x,rule,errors=None):
    b,matrix,P,cols,coef=rule
    ref=m.base if matrix is not None else b[0]
    price=np.full(len(x),m.c0.spot*(1.+b[1][4]),dtype=x.dtype)
    z=normalized(m,x,ref,price,matrix is not None)
    slope=m.c0.spot*(x[:,14:16]-ref[14:16])/m.widths[12:14]
    initial=z[:,11:13].copy()
    def calculate(only):
        q=base(z,b,matrix,only)
        if P is not None:
            F=phi(z@P[:-1]+P[-1],cols)
            q+=F@(coef[:,4:5] if only else coef)
        return q
    # Iterate the same scalar cash identity regardless of history.
    for _ in range(3):
        delta=calculate(True)[:,0]-b[1][4]
        z[:,11:13]=initial+delta[:,None]*slope
    values=calculate(False)
    if errors is not None:
        used=m.c0.spot*(1.+values[:,4])
        check=normalized(m,x,ref,used,matrix is not None)
        errors.append(np.max(abs((z-check)[:,11:13]*m.widths[12:14]),axis=1))
    return values


def residual(m,x,u,nxt,scaled=True):
    z=wp.operating(m,x,u)
    y=m.successors(x,z)
    flat=y[:,::2].reshape(-1,m.ns)
    v=apply(m,flat,nxt)
    future=wp.operating(m,y.reshape(-1,m.ns),np.repeat(v,2,axis=0))
    return c.equations(m,x,z,future,scaled)


def chunks(m,x,u,nxt,scaled=True):
    h=80 if x.dtype.kind=='c' else 128
    return np.vstack([residual(m,x[k:k+h],u[k:k+h],nxt,scaled) for k in range(0,len(x),h)])


def axes(grad,z,n):
    """Dominant directions of the correction under the training-state metric."""
    _,s,V=np.linalg.svd(z,full_matrices=False)
    X=V.T*s
    L,power,U=np.linalg.svd(grad@X,full_matrices=False)
    require(power[n-1]>0.,'Independent directions')
    return (grad.T@L[:,:n])*np.sqrt(len(z))/power[:n]


def solve_targets(m,x,b,nxt,steps):
    r,v,H,C=b
    eps=1.e-20
    A=residual(m,np.tile(r,(26,1)).astype(complex),v+1j*eps*np.eye(26),nxt).imag.T/eps
    inv=np.linalg.inv(A)
    u=cr.dec(m,x,b)
    log=[]
    for j in range(steps):
        err=chunks(m,x,u,nxt)
        log.append(float(np.max(abs(err))))
        if log[-1]<5.e-12 or j+1==steps:
            break
        u-=err@inv.T
    require(np.isfinite(u).all() and np.isfinite(log).all(),'Training step')
    return u,log


def at_reference(m,z,ref,stationary):
    x=np.tile(ref.astype(z.dtype),(len(z),1))
    x[:,K]+=z*m.widths[K]
    if stationary:
        x[:,6]=m.k0/(1.-z[:,5]*m.widths[6]/m.k0)-x[:,9:11]@m.p.ramp_weights
    return x


def gradient(m,b,matrix,nxt,z):
    # Direction selection uses the derivative of scaled equation errors only.
    q=(z[:32,None,:]+1.e-20j*np.eye(len(K))).reshape(-1,len(K))
    x=at_reference(m,q,m.base if matrix is not None else b[0],matrix is not None)
    u=base(q,b,matrix)
    d=chunks(m,x,u,nxt).imag/1.e-20
    return d.reshape(32,len(K),26).transpose(0,2,1).reshape(-1,len(K))


def regress(m,b,matrix,z,target,grad,dims):
    cols=powers(dims)
    P=axes(grad,z-z.mean(0),dims[0])
    P=np.vstack((P,-z.mean(0)@P))
    W=phi(z@P[:-1]+P[-1],cols)
    beta,_,rank,_=np.linalg.lstsq(W,target,rcond=1.e-8)
    err=abs(W@beta-target)
    return (b,matrix,P,cols,beta),dict(rank=int(rank),width=int(W.shape[1]),
        physical=float(err[:,:24].max()),portfolio=float(err[:,24:].max()))


def solve(m,f,b,x,nxt,dims,nterms):
    u,log=solve_targets(m,x,b,nxt,10)
    ref=m.base if nterms else b[0]
    z=normalized(m,x,ref,m.c0.spot*(1.+u[:,4]),bool(nterms))
    ids=signature(m,f,z,nterms) if nterms else np.array([],int)
    matrix=sparse_matrix(m,f,ids) if nterms else None
    grad=gradient(m,b,matrix,nxt,z)
    rule,info=regress(m,b,matrix,z,u-base(z,b,matrix),grad,dims)
    info.update(trace=log)
    return rule,info,ids



def rand(m,x,bank,n,seed,T):
    rng=np.random.default_rng(seed)
    rows=[]
    states=x[rng.integers(len(x),size=n)]
    for t in range(T):
        rows.append(states)
        z=wp.operating(m,states,cr.dec(m,states,[b[t] for b in bank]))
        states=m.successors(states,z)[np.arange(n),rng.integers(16,size=n)]
    return rows


def boundary(m,f,b,x,n):
    # Training only. Held-out tests must call f.adjusted directly at the join.
    params=dict(zip(f.evaluate.__func__.__code__.co_freevars,
                    [cell.cell_contents for cell in f.evaluate.__func__.__closure__]))
    z=normalized(m,x,m.base,m.c0.spot*(1.+cr.dec(m,x,b)[:,4]),True)
    ids=signature(m,f,z,n)
    matrix=sparse_matrix(m,f,ids)
    P=params['P']
    beta=params['beta']
    rule=(b,matrix,np.vstack((P,np.zeros((1,P.shape[1])))),powers([16,12,9,6,4]),
          np.column_stack((beta,np.zeros((len(beta),2)))))
    approx=apply(m,x[:32],rule)
    full=c.encode(m,*f.adjusted(x[:32])[:2])
    return rule,dict(n=n,physical=float(np.max(abs(approx[:,:24]-full[:,:24]))),
                     portfolio=float(np.max(abs(approx[:,24:]-full[:,24:]))))


def family(root,key,i,scenario):
    rec=read(rr.OUT)['jobs'][key]
    m,f=c.load(root/'夜间推进_20261223',rr.hs.PLAN['roles'][rec['role']])
    src=root/'高库存持续降载_20261223'/'高库存求解D'/key
    require(digest(src/'joint.npz')==rec['policy'] and digest(src/'solve.json')==rec['solve'],'D')
    tag=f'i{i}_{scenario}'
    with np.load(src/'joint.npz',allow_pickle=False) as d:
        bank=[d[k] for k in read(src/'solve.json')['cases'][tag]['curve']]
        warm=d[tag]
    x0=ot.parent.exp.setup(m,'base',rec['sign'])[0][None]
    x0[0,18]+=rr.hs.PLAN['amounts'][i]*m.c0.q
    x=x0.copy()
    for t,stage in enumerate(rr.jc.case(scenario,3)):
        u=warm[(8**t-1)//7:(8**(t+1)-1)//7]
        x=ot.parent.next_x(m,x,ot.operating(m,x,u,*stage))
    require(np.array_equal(m.prob,np.full(16,1./16.)) and len(x)==512,'Support')
    return m,f,bank,x0,warm,x


def layer(bank,t):
    return [b[t-3] for b in bank]


def train(root,dest,key='reference_0',i=3,scenario='baseline',start=10,
          n=2304,dims=(18,14,12,7,4),seed=202612230202,tail=20,terms=960,endterms=8192):
    import time
    plan=dict(key=key,i=i,scenario=scenario,start=start,n=n,dims=list(dims),
              seed=seed,tail=tail,terms=terms,endterms=endterms)
    out=private_directory(dest)
    write_json(out/'plan.json',dict(plan=plan,sha256_lf=fingerprints(FILES)))
    m,f,bank,x0,warm,x=family(root,key,i,scenario)
    rng=np.random.default_rng(seed+1)
    dev=rand(m,x,bank,n,seed,tail-2)
    nxt,stats=boundary(m,f,layer(bank,tail),dev[-1],endterms)
    print('boundary',stats,flush=True)
    log={'boundary':stats}
    for t in range(tail-1,2,-1):
        clock=time.monotonic()
        data=dev[t-3]
        X=data+.12*(rng.permutation(data)-rng.permutation(data))
        b=layer(bank,t)
        rule,info,ids=solve(m,f,b,X,nxt,dims,terms if t>=start else 0)
        name=out/f'rule{t}.npz'
        with name.open('xb') as stream:
            np.savez(stream,P=rule[2],coef=rule[4],ids=ids)
        test=data[:64]
        info.update(rule=digest(name),probe=float(np.max(abs(chunks(m,test,apply(m,test,rule),nxt,False)))))
        print(t,round(time.monotonic()-clock,1),info['physical'],info['probe'],info['trace'][-1],flush=True)
        log[str(t)]=info
        nxt=rule
    write_json(out/'fit.json',log)
