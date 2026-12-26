"""#495. Solve predecessor planning and portfolio at a fixed physical opening.

The bordered system adds four common decisions. All continuation nodes are
solved with the original full conditions. Other prior choices remain fixed.
"""
import argparse
from datetime import datetime
from pathlib import Path
import numpy as np

from . import delivery_parent_optimum as op
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, private_directory,
                     read, require, write_json)
r,a,b,rr = op.r,op.a,op.b,op.rr
s = a.s
quota = op.risk.src
DOC = ROOT/'references/lc_evidence_delivery_closure_20261226.json'
P = read(DOC)
K = P['solver']
OUT = VERIFY/DOC.name
FILES = [*op.FILES,DOC,Path(__file__).resolve()]
SUB = slice(14,18)


def units(t):
    return np.asarray([t.m.c0.spot,*([t.m.c0.q]*2 if t.mode=='near'
                                  else [t.m.c0.spot]*2),t.m.c0.q])


def reduced(t,hf,u):
    """Unscaled positive-weight mean conditions. Complex-step safe on active faces."""
    m = t.m
    h = np.stack([hf[0],hf[1],-hf[0]-hf[1]])
    y = m.positive_anchor*np.exp(u[:,:24])
    w = y[:,8:11]**(-np.asarray(m.p.gamma[1:]))
    w /= w.sum(0)
    price = y[:,4]@w
    planned = y[:,0]@w[:,0]
    if t.mode=='near':
        pricing = quota.projected(h[None,:],hf[2:3],price[None,:],t.volume,t.unit)[0]
    else:
        pricing = price-hf[2]
    return np.r_[pricing,hf[3]-planned]


def shift(t,x,v,update):
    """dU0=g0+D0 dcommon; eliminate local controls in the four shared equations."""
    g,D = update[0]
    h,w = x[0][0,SUB],v[0]
    step = K['step']
    val = reduced(t,h,w)
    forcing = reduced(t,h,w+1j*step*g).imag/step
    columns = []
    for i,e in enumerate(np.eye(4)):
        du = D[:,:,14+i]
        columns.append(reduced(t,h+1j*step*e,w+1j*step*du).imag/step)
    J = np.stack(columns,axis=1)
    correction = np.linalg.solve(J,-val-forcing)
    require(np.isfinite(correction).all(),'Finite Schur step')
    return correction,float(np.linalg.cond(J))


def advance(t,x,v,update,change,alpha):
    X = [x[0].copy()]
    X[0][:,SUB] += alpha*change
    V = []
    for j,(g,D) in enumerate(update):
        w = v[j]+alpha*g+np.einsum('nas,ns->na',D,X[j]-x[j])
        V.append(w)
        if j<len(v)-1:
            X.append(t.move(X[j],t.allocation(X[j],w)).reshape(-1,t.ns))
    return X,V


def scores(t,x,v):
    state = x[0][0,SUB]
    z = reduced(t,state,v[0])
    require(np.isfinite(z).all() and min(state[2:])>0,'Finite conditional expectations')
    scaled = abs(z/units(t))
    stat = t.measure(x,v)
    peak = max(float(max(abs(z))),float(max(scaled)))
    return dict(previous=z.tolist(),first=peak,root=stat['limit'],limit=max(peak,stat['limit']),
                merit=max(peak,stat['merit']))


def solve(t,x,v,tag,stop_check=None):
    metrics = scores(t,x,v)
    t.trace = [dict(**metrics,alpha=0.)]
    for i in range(K['iterations']):
        if (metrics['limit']<=K['internal'] and
                (stop_check is None or stop_check(t,x,v))):
            break
        update = t.eliminate(x,v)
        step,condition = shift(t,x,v,update)
        for j in range(K['backtrack']+1):
            alpha = 2.**(-j)
            try:
                y,w = advance(t,x,v,update,step,alpha)
                cur = scores(t,y,w)
            except (ValueError,ArithmeticError,RuntimeWarning):
                continue
            if cur['merit']<metrics['merit']:
                metrics,x,v = cur,y,w
                t.trace.append(dict(**metrics,alpha=alpha,condition=condition))
                print(tag,i+1,alpha,metrics['limit'],datetime.now().isoformat(),flush=True)
                break
        else:
            break
        del update
    return x,v


def rebuild(t,x0,v):
    x = [x0]
    for w in v[:-1]:
        x.append(t.move(x[-1],t.allocation(x[-1],w)).reshape(-1,t.ns))
    return x


def twins(x0,t):
    z = np.repeat(x0,2,axis=0)
    z[::2,3] -= 2.*t.m.p.shock_scales[3]
    return z


def control(study,t,depth=2):
    """Check the bordered solver on a known complete #441 subtree."""
    path = s.folder(study/'实据校核_20261225'/'提前兑现A',t.ix,t.mode,5)
    t.s = t.center.copy()
    rec,states,pol = s.read_solution(t,path,5)
    require(rec['artifact']==t.origin and 1<=depth<=4,'Certified input')
    layer = 5-depth
    xs = [z[:8**(j+1)].copy() for j,z in enumerate(states[layer:])]
    vs = [z[:8**(j+1)].copy() for j,z in enumerate(pol[layer:])]
    old = xs[0][0,SUB].copy()
    init = scores(t,xs,vs)
    require(init['limit']<=K['required'],'Known conditional decisions')
    sibling = twins(xs[0],t)
    parent = t.allocation(states[layer-1][:1],pol[layer-1][:1])
    rr.close(sibling,t.m.successors(states[layer-1][:1],parent)[0])
    direct = op.necessary(t,sibling,np.repeat(vs[0],2,axis=0))
    rr.close([direct['plan'],direct['all_owners']],0.,K['required'])
    # Small deterministic disturbance to the two inherited prices and quantities.
    xs[0][:,16] += 1.e-5*t.m.c0.spot
    xs[0][:,17] -= 1.e-5*t.m.c0.q
    start = rebuild(t,xs[0],vs)
    x,v = solve(t,start,vs,'control')
    final = scores(t,x,v)
    delta = max(float(np.max(abs(u-w))) for u,w in zip(v,vs))
    policy = float(np.max(abs(x[0][0,SUB]-old)))
    result = dict(ix=t.ix,mode=t.mode,depth=depth,known=init['limit'],start=t.trace[0]['limit'],
                 steps=len(t.trace)-1,limit=final['limit'],policy=policy,controls=delta)
    print('positive',result,flush=True)
    require(final['limit']<=K['required'] and max(policy,delta)<=K['required'] and
            len(t.trace)>1,'Positive control must return to known branch')
    return result
