"""A stationary continuation correction fitted on independently shifted wealth histories."""
import argparse
from pathlib import Path

import numpy as np

from . import continuation as cn,feed_projection as pr
from .record import digest,fingerprints,private_directory,require,write_json

FILES=[*cn.FILES,Path(__file__).resolve()]
PLAN=dict(seed=202612232041,paths=32,horizon=56,terms=32768,dimensions=pr.PLAN['dims'],
          source='D propagation for independent high stock training states; no held-out nodes')
wp,fp=cn.wp,pr.fp


def jacobian(m,rule,point):
    x=np.tile(point,(24,1)).astype(complex)
    v=cn.apply(m,x,rule)
    dv=1.e-20j*np.eye(24,26)
    A=cn.residual(m,x,v+dv,rule).imag[:,fp.KEEP].T/1.e-20
    z=wp.operating(m,x,v)
    y=m.successors(x,z)
    u=y[:,::2].reshape(-1,m.ns)
    w=np.vstack([cn.apply(m,u[k:k+32],rule) for k in range(0,len(u),32)])
    child=wp.operating(m,y.reshape(-1,m.ns),np.repeat(w+np.repeat(dv,8,axis=0),2,axis=0))
    B=cn.c.equations(m,x,z,child,True).imag[:,fp.KEEP].T/1.e-20
    return A,B


def fit(root,out):
    private_directory(out)
    m,f,bank,x0,_,x=cn.family(root,'reference_0',3,'baseline')
    n,H=PLAN['paths'],PLAN['horizon']
    data=cn.rand(m,x,bank,1024,PLAN['seed'],18)[-1]
    rule,bound=cn.boundary(m,f,cn.layer(bank,20),data,PLAN['terms'])
    x=data[:n]
    idx=cn.K
    rng=np.random.default_rng(PLAN['seed']+1)
    signs=rng.integers(16,size=(H,n))
    seq=[]
    for t in range(H):
        controls=cn.apply(m,x,rule)
        z=wp.operating(m,x,controls)
        y=m.successors(x,z)
        u=y[:,::2].reshape(-1,m.ns)
        v=np.vstack([cn.apply(m,u[k:k+32],rule) for k in range(0,len(u),32)])
        child=wp.operating(m,y.reshape(-1,m.ns),np.repeat(v,2,axis=0))
        current=fp.coordinates(m,x,z['spot'],idx)
        after=fp.coordinates(m,y.reshape(-1,m.ns),child['spot'],idx).reshape(n,16,len(idx))
        errors=cn.c.equations(m,x,z,child,True)
        seq.append((x,current,after[:,::2],errors))
        x=y[np.arange(n),signs[t]]
        if t%10==0:
            print(t,abs(errors[:,fp.KEEP]).max(),flush=True)
    states,X,Y,R=[np.concatenate(rows) for rows in zip(*seq,strict=True)]
    A,B=jacobian(m,rule,states.mean(0))
    center=X.mean(0)
    P=pr.directions(X-center,m.real[0])
    today=pr.basis((X-center)@P)
    future=sum(pr.basis((Y[:,k]-center)@P) for k in range(8))/8
    beta,metrics=pr.correction(today,future,R[:,fp.KEEP],A,B)
    print(metrics,flush=True)
    with (out/'train.npz').open('xb') as stream:
        np.savez(stream,states=states,X=X,Y=Y,R=R,A=A,B=B,signs=signs)
    with (out/'extra.npz').open('xb') as stream:
        np.savez(stream,center=center,P=P,beta=beta)
    write_json(out/'fit.json',dict(sha256_lf=fingerprints(FILES),plan=PLAN,boundary=bound,
               correction=digest(out/'extra.npz'),training=digest(out/'train.npz'),metrics=metrics))


def stationary(m,f,center,P,beta):
    class NewRule(type(f)):
        def evaluate(self,z,only_price=False):
            v=super().evaluate(z,only_price)
            a=pr.basis((z[:,:-1]-center)@P)
            if only_price:
                v+=a@beta[:,4:5]
            else:
                v[:,:m.npositive]+=a@beta
            return v
    return NewRule(m,False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    fit(args.base,args.out)
