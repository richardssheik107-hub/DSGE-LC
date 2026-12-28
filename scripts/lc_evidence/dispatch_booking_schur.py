"""#703. Four-step Schur updates for a one-time advance booking."""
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
            and target in (1, 2), 'Booking delivery at layer one or two')
    require(len(x) == len(v) == DEPTH+1, 'Complete four-step booking tree')
    for i, (state, control) in enumerate(zip(x, v, strict=True)):
        n = K**i
        require(rect._array(state, (n, 27+int(i == target)))
                and rect._array(control, (n, 32+int(i == target-1))),
                f'Complete finite booking state and control arrays at layer {i}')
    return int(target)


def eliminate(problem, x, v):
    """Return affine corrections and sensitivities to the inherited states."""
    target = _layout(problem, x, v)
    update = [None]*(DEPTH+1)
    for i in range(DEPTH, -1, -1):
        n, nu = v[i].shape
        ns = x[i].shape[1]
        g, H = np.empty((n, nu)), np.empty((n, nu, ns))
        chunk = 84 if i == DEPTH else 10
        for start in range(0, n, chunk):
            stop = min(start+chunk, n)
            sl = slice(start, stop)
            child = None
            if i < DEPTH:
                child = [a[K*start:K*stop].reshape(stop-start, K, *a.shape[1:])
                         for a in (v[i+1], *update[i+1])]
            # The predecessor sees the extra child control, the booking
            # parent creates a wide state, and delivery consumes that state.
            if target-2 <= i <= target:
                g[sl], H[sl] = rect._block(problem, x[i][sl], v[i][sl], child, i == 0)
            else:
                g[sl], H[sl] = problem.inner.block(x[i][sl], v[i][sl], child)
        require(np.isfinite(g).all() and np.isfinite(H).all(), f'Finite Schur update at layer {i}')
        update[i] = g, H
    return update


def trial(problem, x, v, update, alpha):
    """Damp the affine step once and reconstruct all successor states."""
    _layout(problem, x, v)
    require(len(update) == len(v) and isinstance(alpha, Real) and np.isfinite(alpha),
            'Finite step and one update per booking layer')
    xx, vv = [x[0]], []
    for i, ((g, H), state, control) in enumerate(zip(update, x, v, strict=True)):
        n, nu = control.shape
        require(rect._array(g, (n, nu)) and rect._array(H, (n, nu, state.shape[1])),
                f'Complete finite Schur update at layer {i}')
        u = control + alpha*g
        if i:
            u += np.einsum('nas,ns->na', H, xx[i]-state)
        require(np.isfinite(u).all(), f'Finite trial controls at layer {i}')
        vv.append(u)
        if i < DEPTH:
            y = problem.move(xx[i], problem.allocation(xx[i], u))
            require(rect._array(y, (n, K, x[i+1].shape[1])),
                    f'Complete trial successors at layer {i}')
            xx.append(y.reshape(x[i+1].shape))
    return xx, vv
