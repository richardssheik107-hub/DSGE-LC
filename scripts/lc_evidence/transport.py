"""Transport the change in stationary policy back to the opening decision.

At each date fit the *difference* between two conditional Euler maps. This
neither uses realized validation innovations nor changes the equilibrium test.
"""
import argparse
from pathlib import Path

import numpy as np

from . import shift_tail as st,bridge_read as br
from .record import check_hashes,digest,fingerprints,private_directory,read,require,write_json

cn,wp,pr=br.cn,br.wp,st.pr
FILES=[*br.FILES,*st.FILES,Path(__file__).resolve()]
PLAN=dict(seed=202612232042,points=1280,steps=3,dimensions=pr.PLAN['dims'],cutoff=1.e-6,
          method='Finite differences between conditional equation maps, common full kernel.')


def extra(src):
    meta=read(src/'fit.json')
    check_hashes(meta,st.FILES)
    require(meta['plan']==st.PLAN and meta['correction']==digest(src/'extra.npz') and
            meta['training']==digest(src/'train.npz'),'Stationary policy')
    with np.load(src/'extra.npz',allow_pickle=False) as d:
        return [d[k] for k in ['center','P','beta']]


def coords(m,x,v):
    return st.fp.coordinates(m,x,m.c0.spot*(1.+v[:,4]),cn.K)


def amended(m,x,v,shift):
    center,P,beta=shift
    return v+pr.basis((coords(m,x,v)-center)@P)@beta


def condition(m,x,v,rule,shift):
    z=wp.operating(m,x,v)
    y=m.successors(x,z)
    u=y[:,::2].reshape(-1,m.ns)
    w=cn.apply(m,u,rule)
    if shift is not None:
        w=amended(m,u,w,shift)
    child=wp.operating(m,y.reshape(-1,m.ns),np.repeat(w,2,axis=0))
    return cn.c.equations(m,x,z,child,True)


def transport(m,t,rules,change,x):
    rule,nxt=rules[t],rules[t+1]
    r,c,*_=rule[0]
    A=cn.residual(m,np.tile(r,(26,1)).astype(complex),c+1.e-20j*np.eye(26),nxt).imag.T/1.e-20
    inv=np.linalg.inv(A)
    v=cn.apply(m,x,rule)
    def residual(u,shift):
        h=8 if t==19 else 128
        return np.vstack([condition(m,x[k:k+h],u[k:k+h],nxt,shift) for k in range(0,len(x),h)])
    base=residual(v,None)
    delta=np.zeros_like(v)
    trace=[]
    for _ in range(PLAN['steps']):
        diff=residual(v+delta,change)-base
        trace.append(float(np.max(abs(diff))))
        delta-=diff@inv.T
    z=coords(m,x,v)
    center=z.mean(0)
    if 3*t<16:
        # Each month at most three non-collateral signs add first-order variation.
        # Never normalize a predetermined vintage by round-off error.
        _,s,V=np.linalg.svd(z-center,full_matrices=False)
        r=min(3*t,int(np.sum(s>1.e-4*s[0])))
        P=np.zeros((len(center),16))
        P[:,:r]=V[:r].T*np.sqrt(len(z))/s[:r]
    else:
        P=pr.directions(z-center,m.real[0])
    require(np.isfinite(P).all() and abs(P).max()<1.e5,'Degenerate local coordinates')
    W=pr.basis((z-center)@P)
    beta,_,rank,_=np.linalg.lstsq(W,delta,rcond=PLAN['cutoff'])
    gap=abs(W@beta-delta)
    return (center,P,beta),dict(trace=trace,rank=int(rank),step=float(np.max(abs(delta))),
                                physical=float(gap[:,:24].max()),positions=float(gap[:,24:].max()))


def fit(root,src,tail,out):
    private_directory(out)
    m,f,x0,warm,rules,settings=br.load(root,src)
    require(settings['key']=='reference_0' and settings['i']==3 and settings['scenario']=='baseline'
            and settings['start']==10,'Fixed A design')
    # Generate a separate cloud from D using the same predetermined high opening.
    source=root/'高库存持续降载_20261223'/'高库存求解D'/'reference_0'/'joint.npz'
    require(digest(source)==read(br.rr.OUT)['jobs']['reference_0']['policy'],'D')
    with np.load(source,allow_pickle=False) as d:
        bank=[d['curve3_main_'+k] for k in ('state','value','slope','square')]
    x=x0
    for stage,u in zip(br.jc.case('baseline',3),np.split(warm,[1,9]),strict=True):
        x=cn.ot.parent.next_x(m,x,cn.ot.operating(m,x,u,*stage))
    dev=cn.rand(m,x,bank,PLAN['points'],PLAN['seed'],18)
    rules[20],boundary=cn.boundary(m,f,cn.layer(bank,20),dev[-1],16384)
    center,P,beta=extra(tail)
    change=center,P,np.column_stack((beta,np.zeros((len(beta),2))))
    rng=np.random.default_rng(PLAN['seed']+1)
    log={}
    shifts={}
    for t in range(19,2,-1):
        X=dev[t-3]
        # Small off-support perturbations for training only, never for the innovation kernel.
        X=X+.10*(rng.permutation(X)-rng.permutation(X))
        change,a=transport(m,t,rules,change,X)
        print(t,a,flush=True)
        log[str(t)]=a
        for name,u in zip(('center','P','beta'),change,strict=True):
            shifts[f'{t}_{name}']=u
    with (out/'bridge.npz').open('xb') as stream:
        np.savez(stream,**shifts)
    write_json(out/'fit.json',dict(sha256_lf=fingerprints(FILES),plan=PLAN,
               log=log,boundary=boundary,seed_policy=digest(src/'fit.json'),
               stationary=digest(tail/'fit.json'),rule=digest(out/'bridge.npz')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['base','src','tail','out']:
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    fit(a.base,a.src,a.tail,a.out)
