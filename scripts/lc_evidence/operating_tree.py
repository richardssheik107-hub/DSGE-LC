"""Time-varying operating restrictions, finite stochastic tree with an explicit tail.

Do not change the G6 input files. The receipt constraint belongs only to the
producer's spodumene contract. Customer ore, mica and the other uses keep
separate accounts. A multi-date liquid wealth state carries settlements.
"""
from pathlib import Path

import numpy as np

from . import notice_extension as parent
from .record import require

c,old = parent.c,parent.old
FILES = [*parent.FILES,Path(__file__).resolve()]


def operating(m,x,v,loss,cap):
    z = c.recover(m,x,*c.control(m,v),[0.,loss,0.],0.)
    if cap is None:
        return z
    before = z['raw_buy'][:,0]
    buy = np.where(before.real>cap,cap,before)
    end = z['raw_start'][:,0]+buy-z['raw_use'][:,0]
    charge = .5*m.feed0[0]*(m.kR*((buy-1.)**2-(before-1.)**2)
                            +m.kB*(end**2-z['raw_end'][:,0]**2))
    z['raw_buy'][:,0] = buy
    z['raw_end'][:,0] = end
    for field in ('raw_cost','line_expense','dispatch_cost','cq'):
        z[field] = z[field]+charge
    cash = charge/z['bond_price']
    z['next_bonds'][:,1] -= cash
    z['next_bonds'][:,3] += cash
    z['raw_bond_sum'] -= cash
    return z


def operation(m,case,t,x,v):
    return operating(m,x,v,*case[t])


def evaluate(m,tail,x,case,layers):
    states,errors,raw = [],[],[]
    for t,v in enumerate(layers):
        states.append(x)
        z = operation(m,case,t,x,v)
        y = m.successors(x,z)
        if t+1<len(layers):
            child = operation(m,case,t+1,y.reshape(-1,m.ns),np.repeat(layers[t+1],2,axis=0))
        else:
            child = tail(y,True)
        errors.append(c.equations(m,x,z,child,True))
        raw.append(float(abs(c.equations(m,x,z,child,False)).max()))
        x = y[:,::2].reshape(-1,m.ns)
    return states,errors,dict(raw=raw,scaled=[float(abs(e).max()) for e in errors])


def rule(m,f):
    def apply(y,levels):
        if levels:
            return old.repeat_controls(m,f,y,np.arange(y.size//m.ns)//2)
        return f(y.reshape(-1,m.ns))
    return apply


def eliminate(m,guess,case,t,x,v,residual,down):
    """Child response dv = g + H dx, including the shared parent state feedback."""
    step = 1.e-20
    n,ns = len(x),m.ns
    width = ns+26+1
    test = np.column_stack([x,v])[:,None,:]+1j*step*np.eye(width,width-1)
    xx,uv = np.split(test.reshape(n*width,-1),[ns],axis=1)
    z = operation(m,case,t,xx,uv)
    if down is None:
        child = guess(m.successors(xx,z),False)
    else:
        below,g,H = [np.repeat(a,2,axis=0).reshape(n,16,*a.shape[1:]) for a in down]
        y = m.successors(xx,z).reshape(n,width,16,ns)
        change = np.einsum('nkdj,ndij->nkdi',y.imag,H)
        change[:,-1] += step*g
        vc = (below[:,None]+1j*change).reshape(-1,26)
        child = operation(m,case,t+1,y.reshape(-1,ns),vc)
    jac = (c.equations(m,xx,z,child,True).imag/step).reshape(n,width,26).transpose(0,2,1)
    rhs = np.concatenate([(residual+jac[:,:,-1])[:,:,None],jac[:,:,:ns]],axis=2)
    coef = np.linalg.solve(jac[:,:,ns:-1],-rhs)
    return coef[:,:,0],coef[:,:,1:]


def update(m,guess,case,layers,states,errors):
    depth = len(layers)
    gains = [None]*depth
    for t in reversed(range(depth)):
        # Bound temporary memory at the deepest Jacobian blocks.
        pieces = []
        for start in range(0,len(states[t]),2):
            part = slice(start,start+2)
            child = slice(start*8,(start+2)*8)
            down = None if t==depth-1 else [a[child] for a in (layers[t+1],*gains[t+1])]
            pieces.append(eliminate(m,guess,case,t,states[t][part],layers[t][part],errors[t][part],down))
        gains[t] = tuple(np.concatenate(seq) for seq in zip(*pieces,strict=True))
    x = states[0]
    new = []
    for t,(g,H) in enumerate(gains):
        v = layers[t]+g+np.einsum('nij,nj->ni',H,x-states[t])
        new.append(v)
        if t+1<depth:
            x = parent.next_x(m,x,operation(m,case,t,x,v))
    return new


def improve(m,tail,guess,x,case,layers,iterations=6,raw=2.e-11,scaled=3.e-8):
    require(len(case)==len(layers),'Solve dates')
    trace = []
    for j in range(iterations+1):
        states,errors,norm = evaluate(m,tail,x,case,layers)
        trace.append(norm)
        require(np.isfinite(norm['scaled']).all(),'Nonfinite step')
        if (max(norm['raw'])<=raw and max(norm['scaled'])<=scaled) or j==iterations:
            break
        layers = update(m,guess,case,layers,states,errors)
    return layers,trace
