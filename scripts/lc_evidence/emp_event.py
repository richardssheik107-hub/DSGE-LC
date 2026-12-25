"""A two-date stochastic equilibrium with temporary independent route surprises.

At the parent all 64 outcomes enter a single nonlinear conditional expectation.
Every child uses the same frozen continuation and the same probability law.
"""
import argparse
from itertools import product
from pathlib import Path
from types import FunctionType

import numpy as np

from . import emp_paths as ep, emp_supply as sup, operating_tree as ot
from .record import ROOT,digest,fingerprints,private_directory,read,require,write_json

DOC = ROOT/'references/lc_evidence_emp_event_20261225.json'
PLAN = read(DOC)
FILES = list(dict.fromkeys([*ep.FILES,*ot.FILES,*sup.FILES,DOC,Path(__file__).resolve()]))
DIRECTIONS = np.asarray(list(product([-1.,1.],repeat=2)))
ZERO = np.zeros(4)


def calendar(name):
    slots,ore = PLAN['events'][name]
    return np.column_stack([slots*DIRECTIONS,ore*DIRECTIONS])


def allocation(m,x,v,d):
    z = sup.technology(m,x,*ot.c.control(m,v),d)
    z['settlement_error'] = np.zeros(len(x))
    return z


def operation(m,case,t,x,v):
    require(t==1,'Leaf')
    return allocation(m,x,v,case)


eliminate = FunctionType(ot.eliminate.__code__,dict(ot.eliminate.__globals__,operation=operation))


def parent(m,x,v,U,events):
    # U has four groups x n states x 8 effective original branches.
    z = allocation(m,x,v,ZERO)
    y = m.successors(x,z)
    n = len(x)
    f = [allocation(m,y.reshape(-1,27),np.repeat(u,2,axis=1).reshape(-1,26),d)
         for u,d in zip(U,events,strict=True)]
    future = {k:np.stack([a[k].reshape(n,16,*a[k].shape[1:]) for a in f],
                         axis=1).reshape(n,16*len(f),*f[0][k].shape[1:]) for k in f[0]}
    def residual(scaled):
        return m.conditions(x,z,future,scaled,np.full(16*len(f),1/(16*len(f)))).reshape(n,26)
    return residual(True),residual(False),y


def evaluate(m,tail,x,v,U,events):
    r,p,y = parent(m,x,v,U[:,None],events)
    X = y[0,::2]
    leaves = []
    raw = [float(abs(p).max())]
    for d,u in zip(events,U,strict=True):
        a = allocation(m,X,u,d)
        child = tail(m.successors(X,a),True)
        leaves.append(ot.c.equations(m,X,a,child,True))
        raw.append(float(abs(ot.c.equations(m,X,a,child,False)).max()))
    residual = np.stack(leaves)
    return r,residual,X,dict(raw=raw,scaled=[float(abs(r).max()),float(abs(residual).max())])


def update(m,guess,x,v,U,events,r,residual,X):
    # Eliminate the 26-by-26 leaf blocks, including the derivative w.r.t.
    # the inherited state. Different supply outcomes need different gains.
    g,H = [],[]
    for d,u,err in zip(events,U,residual,strict=True):
        blocks = [eliminate(m,guess,d,1,X[j:j+2],u[j:j+2],err[j:j+2],None)
                  for j in range(0,8,2)]
        a,b = [np.concatenate(p) for p in zip(*blocks,strict=True)]
        g.append(a)
        H.append(b)
    g,H = np.stack(g),np.stack(H)
    step = 1.e-20
    dv = v+1j*step*np.eye(27,26)
    xx = np.repeat(x.astype(complex),27,axis=0)
    y = m.successors(xx,allocation(m,xx,dv,ZERO))[:,::2]
    delta = np.einsum('wrd,arid->awri',y.imag,H)
    delta[:,-1] += step*g
    jac = parent(m,xx,dv,U[:,None]+1j*delta,events)[0].imag/step
    move = np.linalg.solve(jac[:26].T,-r[0]-jac[-1])
    new = v+move
    ynew = m.successors(x,allocation(m,x,new,ZERO))[0,::2]
    return new,U+g+np.einsum('rd,arid->ari',ynew-X,H)


def improve(m,tail,guess,x,v,U,events,steps,limits):
    history = []
    for count in range(1+steps):
        r,residual,X,err = evaluate(m,tail,x,v,U,events)
        history.append(err)
        require(np.isfinite(err['raw']+err['scaled']).all(),'Non-finite solve')
        if count==steps or (max(err['raw'])<=limits[0] and max(err['scaled'])<=limits[1]):
            break
        v,U = update(m,guess,x,v,U,events,r,residual,X)
    return v,U,history


def start(m,sign):
    x = m.base[None].copy()
    x[:,:4] += m.eps[sign]*m.p.shock_scales
    return x


def rules(m,f):
    jets = f.adjusted.__globals__['jets']
    bare = ep.sp.rp.fp.a.prior.pa.qp.frozen_class(jets)(m,False)
    return (ot.rule(m,f),ot.rule(m,ot.c.tangent_policy(m,bare,degree=3)),
            ot.rule(m,ot.c.tangent_policy(m,bare,degree=2)))


def solve(m,f,tools,sign,name):
    tail,cheap,guess = tools
    x = start(m,sign)
    v = ot.c.encode(m,*f.adjusted(x)[:2])
    X = m.successors(x,f(x))[0,::2]
    events = calendar(name)
    if name=='none':
        events = events[:1]
    U = np.tile(ot.c.encode(m,*f.adjusted(X)[:2]),(len(events),1,1))
    v,U,warm = improve(m,cheap,guess,x,v,U,events,PLAN['iterations'][0],[2.e-11,3.e-8])
    v,U,trace = improve(m,tail,guess,x,v,U,events,PLAN['iterations'][1],PLAN['stop'])
    if name=='none':
        U = np.repeat(U,4,axis=0)
    return v,U,dict(warm=warm,trace=trace)


def run(root,out,state,signs,events,resume):
    m,f,info = ep.frozen(root,state)
    tools = rules(m,f)
    meta = dict(sha256_lf=fingerprints(FILES),plan=PLAN,state=state,policy=info['policy'],
                correction=info['correction'],stock=info['sample'])
    require((m.eps[::2,:3]==m.eps[1::2,:3]).all() and np.all(m.prob==1./16),'Base kernel')
    for j in signs:
        for name in events:
            folder = out/state/name/str(j)
            if resume and (folder/'audit.json').is_file():
                v = read(folder/'audit.json')
                require(v['meta']==meta and v['name']==name and v['sign']==j
                        and v['file']==digest(folder/'controls.npz'),'Resume')
                continue
            private_directory(folder)
            v,U,trace = solve(m,f,tools,j,name)
            file = folder/'controls.npz'
            with file.open('xb') as h:
                np.savez(h,now=v,children=U)
            write_json(folder/'audit.json',dict(meta=meta,name=name,sign=j,file=digest(file),**trace))
            print(state,j,name,len(trace['trace']),max(trace['trace'][-1]['raw']),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--state',choices=PLAN['states'],required=True)
    p.add_argument('--signs',type=int,nargs='+',choices=range(0,16,2),default=range(0,16,2))
    p.add_argument('--events',nargs='+',choices=PLAN['events'],default=list(PLAN['events']))
    p.add_argument('--resume',action='store_true')
    run(**vars(p.parse_args()))
