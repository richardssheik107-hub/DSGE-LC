"""Moving reference states for a stochastic finite-horizon inventory calculation.

A centre is the mean successor state, never an innovation used in expectations.
Each node uses all 16 signs. The next local graph settles both inherited
positions at the same endogenous price, including off-centre price changes.
"""
from pathlib import Path

import numpy as np

from . import operating_tree as ot
from .record import require

c = ot.c
FILES = [*ot.FILES,Path(__file__).resolve()]


def feedback(m,x,ref,v,H):
    """Hold old h,F at reference and give each owner its exact relative settlement in bonds."""
    dx = x-ref
    h = x[:,14:16]
    dh = dx[:,14:16].copy()
    dif = dh*(m.c0.spot*(1.+v[4])-ref[16])-h*dx[:,16,None]
    dx[:,14:17] = 0.
    dx[:,12:14] += dif
    offset = dx@H.T
    gain = m.c0.spot*dh@H[:,12:14].T
    # dP = P0*(offset_P + gain_P*dP/P0)
    return v+offset+gain*(offset[:,4]/(1.-gain[:,4]))[:,None]


def operating(m,x,v):
    return ot.operating(m,x,v,0.,None)


def derivative(m,f,x):
    trial = x+1j*1.e-20*np.eye(m.ns)
    return (c.encode(m,*f.adjusted(trial)[:2]).imag/1.e-20).T


def graph(m,x,v,nxt,w,L,only=False):
    n = m.ns
    size = 1 if only else 1+n+m.nu
    a = np.r_[x,v]+1j*1.e-20*np.eye(size,n+m.nu,k=-1)
    u,b = a[:,:n],a[:,n:]
    z = operating(m,u,b)
    y = m.successors(u,z).reshape(-1,n)
    pred = feedback(m,y,nxt,w,L)
    child = operating(m,y,pred)
    F = c.equations(m,u,z,child,True)
    if only:
        return F[0].real
    J = F[1:].imag.T/1.e-20
    E = F[0].real
    k = np.linalg.solve(J[:,n:],-np.column_stack([E,J[:,:n]]))
    return k[:,0],k[:,1:],float(abs(E).max())


def centres(m,x,v):
    states = [x]
    for u in v:
        state = states[-1][None]
        z = operating(m,state,u[None])
        states.append(m.prob@m.successors(state,z)[0])
    return np.stack(states)


def extend(m,rule,x,v,steps=9,kind='poly'):
    T = len(v)
    log = []
    for step in range(steps):
        states = centres(m,x,v)
        lines = np.empty((T+1,m.nu,m.ns))
        targets = np.empty((T+1,m.nu))
        final = states[-1] if kind=='poly' else m.base
        lines[-1] = derivative(m,rule,final)
        anchor = c.encode(m,*rule.adjusted(final[None])[:2])[0]
        targets[-1] = feedback(m,states[-1:],final,anchor,lines[-1])[0]
        errors = []
        for t in reversed(range(T)):
            g,lines[t],r = graph(m,states[t],v[t],states[t+1],targets[t+1],lines[t+1])
            targets[t] = v[t]+g
            errors.append(r)
        log.append([max(errors),float(abs(targets[:-1]-v).max())])
        if max(log[-1])<1.e-10 or step+1==steps:
            break
        new = []
        current = x[None]
        for t in range(T):
            control = feedback(m,current,states[t],targets[t],lines[t])
            new.append(control[0])
            z = operating(m,current,control)
            current = (m.prob@m.successors(current,z)[0])[None]
        v = np.array(new)
    return states,np.vstack([v,targets[-1]]),lines,log


def trial(m,f,index,amounts,T,offset=False,kind='poly',steps=8):
    rule = c.tangent_policy(m,f,3)
    orig = derivative(m,rule,m.base)
    states = np.tile(m.base,(T+1,1))
    H = np.tile(orig,(T+1,1,1))
    a = np.tile(c.encode(m,*rule.adjusted(m.base[None])[:2])[0],(T+1,1))
    for amount in amounts:
        x = ot.parent.exp.setup(m,'base',index)[0]
        x[18] += amount*m.c0.q
        if offset:
            x[12] -= amount*m.c0.q*m.c0.spot
            x[13] += amount*m.c0.q*m.c0.spot
        current = x[None]
        warm = []
        for t in range(T):
            u = feedback(m,current,states[t],a[t],H[t])
            z = operating(m,current,u)
            warm.append(u[0])
            current = (m.prob@m.successors(current,z)[0])[None]
        states,a,H,log = extend(m,rule,x,np.array(warm),steps,kind)
        yield states,a,H,log
