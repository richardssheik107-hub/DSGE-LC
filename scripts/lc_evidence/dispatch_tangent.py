"""#735. Reuse the #607 Schur Jacobian for several local parameter derivatives.

At fixed archived (x, v) evaluate residual(t, x, v) at theta +/- h and pass
central(plus, minus, h) for each column of solve. Restore the base parameters
before solve and check. The independent opening derivative is dx0, default 0.
A selected complex-step face describes a local tangent only. Compare perturbed
faces and step sizes separately before interpreting a response. The caller
authenticates the signed base equilibrium and retains the original scores.
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import live_tree, dispatch_parallel as parallel
from .record import require


FILES = list(dict.fromkeys([*live_tree.FILES, *parallel.FILES, Path(__file__).resolve()]))
STEP = live_tree.P['step']
K = live_tree.K


class Residual(NamedTuple):
    eq: list
    transition: list


def _layers(arrays, width, first, end, complex_ok=False):
    require(len(arrays) == end-first+1 and all(
        a.shape == (K**j, width) and a.dtype.kind in ('fc' if complex_ok else 'f')
        and np.isfinite(a).all() for j,a in enumerate(arrays, first)),
        'Finite ordered state or control layers')


def _layout(t, x, v, complex_ok=False):
    depth = len(v)-1
    require(1 <= depth <= 4, 'One to four transitions')
    _layers(x, t.ns, 0, depth, complex_ok)
    _layers(v, t.nu, 0, depth, complex_ok)
    return depth


def _forcing(t, d, depth):
    _layers(d.eq, t.nu, 0, depth)
    _layers(d.transition, t.ns, 1, depth)


def residual(t, x, v):
    """Scaled dynamic equations and original leaf at independent states.

    transition[j] = x[j+1] - move(x[j], allocation(x[j], v[j])). Neither
    the initial state nor future controls are regenerated under perturbation.
    """
    depth = _layout(t, x, v, True)
    eq, transition = [], []
    for j in range(depth):
        z = t.allocation(x[j], v[j])
        later = t.allocation(x[j+1], v[j+1])
        eq.append(t.equations(x[j], z, later, True))
        transition.append(x[j+1]-t.move(x[j], z).reshape(-1, t.ns))
        del z, later
    eq.append(t.residual(x[-1], v[-1]))
    _layers(eq, t.nu, 0, depth, True)
    _layers(transition, t.ns, 1, depth, True)
    return Residual(eq, transition)


def central(plus, minus, h):
    """Partial residual derivative. h is the one-sided displacement."""
    require(isinstance(h, (int, float, np.floating)) and not isinstance(h, bool)
            and np.isfinite(h) and h > 0., 'Finite positive displacement')
    def difference(a, b):
        require(a.shape == b.shape and a.dtype.kind == b.dtype.kind == 'f',
                'Matching real perturbation arrays')
        r = (a-b)/(2.*h)
        require(np.isfinite(r).all(), 'Finite central difference')
        return r
    return Residual(*[[difference(a,b) for a,b in zip(p,m,strict=True)]
                      for p,m in zip(plus,minus,strict=True)])


def _block(t, x, v, j, rows, seed, child, columns):
    """Complex-step specialization of live_tree.Tree.block with q affine columns."""
    ns, nu = t.ns, t.nu
    n, width, q = rows.stop-rows.start, len(seed), len(columns)
    X = (x[j][rows,None]+seed[None,:,:ns]).reshape(n*width, ns)
    U = (v[j][rows,None]+seed[None,:,ns:]).reshape(n*width, nu)
    if child is None:
        r = t.residual(X, U)
    else:
        sub = slice(K*rows.start, K*rows.stop)
        z = t.allocation(X, U)
        dy = t.move(X,z).imag.reshape(n,width,K,ns).copy()
        # On each affine column dx' = move_x dx + move_v dv - transition_theta.
        dy[:,-q:] -= STEP*np.stack([d.transition[j][sub] for d in columns], 1).reshape(
            n,K,q,ns).swapaxes(1,2)
        rule = child[sub].reshape(n,K,nu,ns+q)
        du = np.einsum('nlbs,nbas->nlba',dy,rule[:,:,:,:ns])
        du[:,-q:] += STEP*rule[:,:,:,ns:].transpose(0,3,1,2)
        # Use saved child levels even when the transition residual is tiny.
        Y = x[j+1][sub].reshape(n,1,K,ns)+1j*dy
        C = v[j+1][sub].reshape(n,1,K,nu)+1j*du
        future = t.allocation(Y.reshape(-1,ns), C.reshape(-1,nu))
        r = t.equations(X,z,future,True)
    jac = r.imag.reshape(n,width,nu).transpose(0,2,1)/STEP
    jac[:,:,-q:] += np.stack([d.eq[j][rows] for d in columns], axis=2)
    # No base Newton correction: solve only for derivatives at saved levels.
    rhs = -np.concatenate((jac[:,:,:ns], jac[:,:,-q:]), axis=2)
    return np.linalg.solve(jac[:,:,ns:ns+nu], rhs)


def _forward(t, x, v, rules, columns, initial):
    ns, nu, q = t.ns, t.nu, len(columns)
    dx, dv = [initial[None].copy()], []
    for j, policy in enumerate(rules):
        u = np.einsum('nas,nqs->nqa',policy[:,:,:ns],dx[j])+policy[:,:,ns:].swapaxes(1,2)
        dv.append(u)
        if j+1 == len(rules):
            break
        X = (x[j][:,None]+1j*STEP*dx[j]).reshape(-1,ns)
        U = (v[j][:,None]+1j*STEP*u).reshape(-1,nu)
        d = t.move(X,t.allocation(X,U)).imag.reshape(len(x[j]),q,K,ns)/STEP
        successor = d.swapaxes(1,2).reshape(-1,q,ns)
        successor -= np.stack([a.transition[j] for a in columns], axis=1)
        dx.append(successor)
    require(all(np.isfinite(a).all() for a in dx+dv), 'Finite tangent responses')
    return [([a[:,i] for a in dx], [a[:,i] for a in dv]) for i in range(q)]


def solve(t, x, v, columns, dx0=None):
    """Return [(dx, dv), ...] for 1–18 partial residuals and optional (q, ns) dx0."""
    depth = _layout(t,x,v)
    q = len(columns)
    require(1 <= q <= 18, 'Sixteen step columns and up to two opening directions')
    for d in columns:
        _forcing(t,d,depth)
    initial = np.zeros((q,t.ns)) if dx0 is None else np.asarray(dx0)
    require(initial.shape == (q,t.ns) and initial.dtype.kind in 'fiu' and np.isfinite(initial).all(),
            'One real opening derivative per column')
    seed = np.eye(t.ns+t.nu+q,t.ns+t.nu)*(1j*STEP)
    rules = [None]*(depth+1)
    with parallel._single_thread(), np.errstate(all='raise',under='ignore'):
        for j in range(depth,-1,-1):
            n = len(x[j])
            policy = np.empty((n,t.nu,t.ns+q))
            child = None if j==depth else rules[j+1]
            chunk = max(1,(2304 if child is None else 384)//len(seed))
            for start in range(0,n,chunk):
                rows = slice(start,min(start+chunk,n))
                policy[rows] = _block(t,x,v,j,rows,seed,child,columns)
            require(np.isfinite(policy).all(), 'Finite Schur tangent')
            rules[j] = policy
        return _forward(t,x,v,rules,columns,initial.astype(float))


def check(t, x, v, d, dx, dv, dx0=None):
    """Replay J(dx,dv) + d on the original equations without Schur elimination."""
    depth = _layout(t,x,v)
    _layout(t,dx,dv)
    _forcing(t,d,depth)
    target = np.zeros(t.ns) if dx0 is None else np.asarray(dx0)
    require(target.shape == (t.ns,) and target.dtype.kind in 'fiu' and np.isfinite(target).all(),
            'One opening derivative')
    X = [a+1j*STEP*b for a,b in zip(x,dx,strict=True)]
    V = [a+1j*STEP*b for a,b in zip(v,dv,strict=True)]
    r = residual(t,X,V)
    def peaks(values, source):
        return [float(np.max(abs(a.imag/STEP+b))) for a,b in zip(values,source,strict=True)]
    eq, transition = peaks(r.eq,d.eq), peaks(r.transition,d.transition)
    opening = float(np.max(abs(dx[0][0]-target)))
    limit = max(opening,*eq,*transition)
    require(np.isfinite(limit), 'Finite tangent replay')
    return dict(eq=eq, transition=transition, opening=opening, limit=limit)
