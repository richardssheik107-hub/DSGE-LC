"""Inventory transient. Strictly distinguish the finite equilibrium and continuation error."""
from pathlib import Path
import numpy as np
from . import wealth_path as wp
from .record import require

ot,c = wp.ot,wp.c
FILES = [*wp.FILES,Path(__file__).resolve()]


def budget_graph(m,x,v,mode):
    """Boundary control function, not an ex-post filter on the computed tree.

    At fixed quantities solve the CES identity for spot at given wage, or
    vice versa. Enforce labour supply and distribute residual resources with
    the projected relative consumption weights. No dynamic claim at this date.
    """
    p = m.p
    z = wp.operating(m,x,v)
    q = v.copy()
    exponent = 1.-p.epsilon
    u = (1.-z['omega'])*z['p0']**exponent
    b = z['omega']*z['pb']**exponent
    if mode=='price':
        ratio = ((1.-u)/b)**(1./(exponent*(1.-p.labor_share)))
        q[:,4] = (1.+q[:,4])*ratio-1.
    elif mode=='wage':
        wage = np.ones_like(u)
        for _ in range(4):
            f1 = u*wage**exponent
            f2 = b*wage**(exponent*p.labor_share)
            wage -= (f1+f2-1.)*wage/(exponent*(f1+p.labor_share*f2))
        q[:,3] = (1.+q[:,3])*wage-1.
    else:
        raise ValueError(mode)
    a = wp.operating(m,x,q)
    worker = (a['w']/(p.labor_weight*a['nw']**p.labor_elasticity_power))**(1./p.gamma[0])
    rest = a['consumption'][:,1:].sum(1)
    target = a['consumption'].sum(1)+a['bond_price']*a['raw_bond_sum']-worker
    q[:,7] = worker/m.positive_anchor[7]-1.
    q[:,8:11] = (1.+q[:,8:11])*(target/rest)[:,None]-1.
    return q


def local(m,centres,t,mode):
    ref,v,h = (a[t] for a in centres)
    def control(x):
        return budget_graph(m,x,wp.feedback(m,x,ref,v,h),mode)
    def tail(y,levels):
        x = y.reshape(-1,m.ns)
        return wp.operating(m,x,control(x))
    return control,tail


def seed(m,centres,depth):
    x = centres[0][:1]
    rows = []
    for t in range(depth):
        v = wp.feedback(m,x,*(a[t] for a in centres))
        rows.append(v)
        x = ot.parent.next_x(m,x,wp.operating(m,x,v))
    return rows


def factor(m,centres,depth,tail):
    """Approximate Jacobian only. The residual always uses the full conditional tree."""
    X,V,H = centres
    gains = []
    step = 1.e-20
    for t in reversed(range(depth)):
        a = np.r_[X[t],V[t]]+1j*step*np.eye(m.nu+m.ns)
        x,u = a[:,:m.ns],a[:,m.ns:]
        z = wp.operating(m,x,u)
        y = m.successors(x,z)
        if t+1==depth:
            child = tail(y,False)
        else:
            flat = y.reshape(-1,m.ns)
            w = wp.feedback(m,flat,X[t+1],V[t+1],H[t+1])
            child = wp.operating(m,flat,w)
        J = (c.equations(m,x,z,child,True).imag/step).T
        A = np.linalg.inv(J[:,m.ns:])
        gains.append((A,-A@J[:,:m.ns]))
    return gains[::-1]


def backward(m,layers,states,errs,gains):
    g = None
    steps = []
    for t in reversed(range(len(layers))):
        A,H = gains[t]
        rhs = errs[t]
        if g is not None:
            x = states[t].astype(complex)
            z = wp.operating(m,x,layers[t].astype(complex))
            y = m.successors(x,z)
            vs = np.repeat(layers[t+1]+1.e-20j*g,2,axis=0)
            cc = wp.operating(m,y.reshape(-1,m.ns),vs)
            rhs = rhs + c.equations(m,x,z,cc,True).imag/1.e-20
        g = -rhs@A.T
        steps.append(g)
    new = []
    x = states[0]
    for t,du in enumerate(reversed(steps)):
        v = layers[t]+du+(x-states[t])@gains[t][1].T
        new.append(v)
        if t+1<len(layers):
            x = ot.parent.next_x(m,x,wp.operating(m,x,v))
    return new


def quick(m,centres,depth,mode):
    _,tail = local(m,centres,depth,mode)
    layers = seed(m,centres,depth)
    case = [(0.,None)]*depth
    trace = []
    gains = factor(m,centres,depth,tail)
    for j in range(25):
        states,errors,norm = ot.evaluate(m,tail,centres[0][:1],case,layers)
        trace.append(norm)
        if max(norm['raw'])<1.e-11 and max(norm['scaled'])<3.e-9:
            break
        if j==24:
            break
        layers = backward(m,layers,states,errors,gains)
    return layers,trace
