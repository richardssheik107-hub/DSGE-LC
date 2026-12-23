"""Widen synthetic training trajectories without using any failed or market observation."""
import argparse
from pathlib import Path
import numpy as np

from . import shift_tail as st
from .record import digest,fingerprints,private_directory,require,write_json

cn,wp,pr,fp=st.cn,st.wp,st.pr,st.fp
FILES=[*st.FILES,Path(__file__).resolve()]
PLAN=dict(seed=202612232131,paths=48,horizon=144,terms=32768,dimensions=pr.PLAN['dims'],
          source='Distinct D training cloud and fresh innovations. No test states.')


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
    A,B=st.jacobian(m,rule,states.mean(0))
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



if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    fit(args.base,args.out)
