"""#689. Four-step Schur updates for a single contingent production schedule."""
from numbers import Real
from pathlib import Path

import numpy as np

from . import dispatch_defer_schur as rect
from .record import require


FILES = [*rect.FILES, Path(__file__).resolve()]
K = rect.K
DEPTH = 4


def _layout(problem, x, v):
    """Return the delivery layer. Only its parent posts a two-level schedule."""
    j = problem.j
    require(isinstance(j, (int, np.integer)) and not isinstance(j, bool) and j in (1, 2),
            'Delivery at layer one or two')
    require(len(x) == len(v) == DEPTH+1, 'Complete four-step contingent tree')
    for i, (state, control) in enumerate(zip(x, v, strict=True)):
        rows = K**i
        require(rect._array(state, (rows, 27)) and rect._array(control, (rows, 32+int(i == j-1))),
                f'Complete finite state and control arrays at layer {i}')
    return int(j)


def eliminate(problem, x, v):
    """Compute affine updates and responses to inherited state coordinates."""
    parent = _layout(problem, x, v)-1
    update = [None]*(DEPTH+1)
    for i in range(DEPTH, -1, -1):
        n, nu = v[i].shape
        g, H = np.empty((n, nu)), np.empty((n, nu, 27))
        chunk = 84 if i == DEPTH else 10
        for start in range(0, n, chunk):
            stop = min(start+chunk, n)
            sl = slice(start, stop)
            child = None
            if i < DEPTH:
                child = [a[K*start:K*stop].reshape(stop-start, K, *a.shape[1:])
                         for a in (v[i+1], *update[i+1])]
            # The menu changes the current width at j-1 and the child
            # width at j-2. Its realized target still uses the old x17.
            if i in (parent, parent-1):
                g[sl], H[sl] = rect._block(problem, x[i][sl], v[i][sl], child, i == 0)
            else:
                g[sl], H[sl] = problem.inner.block(x[i][sl], v[i][sl], child)
        require(np.isfinite(g).all() and np.isfinite(H).all(), f'Finite update at layer {i}')
        update[i] = g, H
    return update


def trial(problem, x, v, update, alpha):
    """Damp the affine term once and propagate the actual new states forward."""
    _layout(problem, x, v)
    require(len(update) == len(v) and isinstance(alpha, Real) and np.isfinite(alpha),
            'Finite step and one update per layer')
    xx, vv = [x[0]], []
    for i, ((g, H), state, control) in enumerate(zip(update, x, v, strict=True)):
        n, nu = control.shape
        require(rect._array(g, (n, nu)) and rect._array(H, (n, nu, 27)),
                f'Complete finite Schur update at layer {i}')
        u = control+alpha*g
        if i:
            u += np.einsum('nas,ns->na', H, xx[i]-state)
        require(np.isfinite(u).all(), f'Finite trial controls at layer {i}')
        vv.append(u)
        if i < DEPTH:
            y = problem.move(xx[i], problem.allocation(xx[i], u))
            require(rect._array(y, (n, K, 27)), f'Complete trial successors at layer {i}')
            xx.append(y.reshape(K*n, 27))
    return xx, vv
