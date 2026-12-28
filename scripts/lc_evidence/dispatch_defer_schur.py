"""Schur updates for one root deferral and its first-layer backlog state."""
from pathlib import Path

import numpy as np

from . import live_tree
from .record import require


FILES = [*live_tree.FILES, Path(__file__).resolve()]
K = live_tree.K
STEP = live_tree.P['step']


def _array(value, shape):
    return (isinstance(value, np.ndarray) and value.shape == shape
            and value.dtype.kind in 'fiu' and np.isfinite(value).all())


def _layout(x, v):
    require(len(x) == len(v) and len(x) in (3, 4) and isinstance(x[0], np.ndarray)
            and x[0].ndim == 2 and len(x[0]) > 0, 'Two- or three-step deferral tree')
    roots = len(x[0])
    for j, (a, b) in enumerate(zip(x, v, strict=True)):
        n = roots*K**j
        require(_array(a, (n, 28 if j == 1 else 27)) and _array(b, (n, 33 if j == 0 else 32)),
                'Complete finite deferral state and control layers')


def _block(problem, x, v, child, root):
    """Original complex-step block with separate current and successor widths."""
    n, ns = x.shape
    nu = v.shape[1]
    cv, g, H = child
    nstate = 0 if root else ns
    k = nstate + nu + 1
    perturbation = np.eye(k, k-1)*1j*STEP
    # Even the fixed root state needs complex dtype: transition routines can
    # allocate the successor buffer from the state's dtype before inserting controls.
    state_steps = np.zeros((k, ns), dtype=complex) if root else perturbation[:, :ns]
    X = (x[:, None, :] + state_steps).reshape(n*k, ns)
    V = (v[:, None, :] + perturbation[:, nstate:]).reshape(n*k, nu)

    z = problem.allocation(X, V)
    Y = problem.move(X, z)
    next_ns, next_nu = H.shape[-1], cv.shape[-1]
    require(Y.shape == (n*k, K, next_ns), 'Complete rectangular successor block')
    dy = Y.imag.reshape(n, k, K, next_ns)
    change = np.einsum('nlbs,nbas->nlba', dy, H)
    change[:, -1] += STEP*g
    future = problem.allocation(Y.reshape(-1, next_ns), (cv[:, None] + 1j*change).reshape(-1, next_nu))
    residual = problem.equations(X, z, future, True)
    require(residual.shape == (n*k, nu) and np.isfinite(residual).all(), 'Finite rectangular Schur equations')
    q = residual.reshape(n, k, nu)
    jac = q.imag.transpose(0, 2, 1)/STEP
    rhs = q[:, -1].real + jac[:, :, -1]
    target = -np.concatenate([jac[:, :, :nstate], rhs[:, :, None]], axis=2)
    result = np.linalg.solve(jac[:, :, nstate:-1], target)
    require(np.isfinite(result).all(), 'Finite rectangular Schur update')
    return result[:, :, -1], np.zeros((n, nu, ns)) if root else result[:, :, :ns]


def eliminate(problem, x, v):
    """Return the affine step and inherited-state response for each layer."""
    _layout(x, v)
    depth = len(v)-1
    update = [None]*len(v)
    for j in range(depth, -1, -1):
        n, nu = v[j].shape
        ns = x[j].shape[1]
        g, H = np.empty((n, nu)), np.empty((n, nu, ns))
        chunk = 84 if j == depth else 10
        for i in range(0, n, chunk):
            stop = min(i+chunk, n)
            sl = slice(i, stop)
            child = None
            if j < depth:
                child = [a[K*i:K*stop].reshape(stop-i, K, *a.shape[1:])
                         for a in (v[j+1], *update[j+1])]
            if j >= 2:
                g[sl], H[sl] = problem.inner.block(x[j][sl], v[j][sl], child)
            else:
                g[sl], H[sl] = _block(problem, x[j][sl], v[j][sl], child, j == 0)
        update[j] = g, H
    return update


def trial(problem, x, v, update, alpha):
    """Apply the original damped affine trial with layer-specific successor widths."""
    _layout(x, v)
    require(len(update) == len(v) and np.isscalar(alpha) and np.isrealobj(alpha) and np.isfinite(alpha),
            'Finite step and one update per deferral layer')
    xx, vv = [x[0]], []
    for j, ((g, H), state, control) in enumerate(zip(update, x, v, strict=True)):
        n, nu = control.shape
        require(_array(g, (n, nu)) and _array(H, (n, nu, state.shape[1])), 'Complete finite Schur update')
        u = control + alpha*g
        if j:
            u += np.einsum('nas,ns->na', H, xx[j]-state)
        require(np.isfinite(u).all(), 'Finite deferral trial controls')
        vv.append(u)
        if j+1 < len(v):
            next_state = problem.move(xx[j], problem.allocation(xx[j], u))
            require(_array(next_state, (n, K, x[j+1].shape[1])), 'Complete finite deferral trial successors')
            xx.append(next_state.reshape(x[j+1].shape))
    return xx, vv
