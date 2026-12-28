"""Mixed-width Schur updates for an announced, once-only deferral."""
from numbers import Real
from pathlib import Path

import numpy as np

from . import dispatch_defer_schur as rect
from .record import require


FILES = [*rect.FILES, Path(__file__).resolve()]
K = rect.K
DEPTH = 4


def _layout(problem, x, v):
    target = problem.j
    require(isinstance(target, (int, np.integer)) and not isinstance(target, bool)
            and target in (1, 2), 'Announced deferral target must be layer one or two')
    require(len(x) == len(v) == DEPTH+1, 'Complete four-step announced deferral tree')
    for j, (state, control) in enumerate(zip(x, v, strict=True)):
        n = K**j
        ns = 28 if j == target+1 else 27
        nu = 33 if j == target else 32
        require(rect._array(state, (n, ns)) and rect._array(control, (n, nu)),
                f'Complete finite state and control arrays at layer {j}')
    return target


def eliminate(problem, x, v):
    """Return each layer's affine step and its response to inherited states."""
    target = _layout(problem, x, v)
    update = [None]*(DEPTH+1)
    for j in range(DEPTH, -1, -1):
        n, nu = v[j].shape
        ns = x[j].shape[1]
        g, H = np.empty((n, nu)), np.empty((n, nu, ns))
        chunk = 84 if j == DEPTH else 10
        for i in range(0, n, chunk):
            stop = min(i+chunk, n)
            sl = slice(i, stop)
            child = None
            if j < DEPTH:
                child = [a[K*i:K*stop].reshape(stop-i, K, *a.shape[1:])
                         for a in (v[j+1], *update[j+1])]
            if abs(j-target) <= 1:
                g[sl], H[sl] = rect._block(problem, x[j][sl], v[j][sl], child, j == 0)
            else:
                g[sl], H[sl] = problem.inner.block(x[j][sl], v[j][sl], child)
        if j == 0:
            H.fill(0.)
        update[j] = g, H
    return update


def trial(problem, x, v, update, alpha):
    """Apply the step by propagating states forward from the fixed tree root."""
    _layout(problem, x, v)
    require(len(update) == len(v) and isinstance(alpha, Real) and np.isfinite(alpha),
            'Finite step and one update per announced deferral layer')
    xx, vv = [x[0]], []
    for j, ((g, H), state, control) in enumerate(zip(update, x, v, strict=True)):
        n, nu = control.shape
        require(rect._array(g, (n, nu)) and rect._array(H, (n, nu, state.shape[1])),
                f'Complete finite Schur update at layer {j}')
        u = control + alpha*g
        if j:
            u += np.einsum('nas,ns->na', H, xx[j]-state)
        require(np.isfinite(u).all(), f'Finite trial controls at layer {j}')
        vv.append(u)
        if j < DEPTH:
            next_state = problem.move(xx[j], problem.allocation(xx[j], u))
            require(rect._array(next_state, (n, K, x[j+1].shape[1])),
                    f'Complete finite trial successors at layer {j}')
            xx.append(next_state.reshape(x[j+1].shape))
    return xx, vv
