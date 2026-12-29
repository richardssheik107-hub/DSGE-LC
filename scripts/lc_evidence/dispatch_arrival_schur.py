"""#815. Four transitions, with one extra control at each of the first three layers."""
from numbers import Real
from pathlib import Path

import numpy as np

from . import dispatch_defer_schur as rect
from .record import require


FILES = [*rect.FILES, Path(__file__).resolve()]
K = rect.K
WIDTHS = ((27, 33), (28, 33), (28, 33), (28, 32), (27, 32))
DEPTH = len(WIDTHS) - 1


def _layout(x, v):
    require(K == 8 and len(x) == len(v) == len(WIDTHS), 'Complete four-step arrival tree')
    for i, (ns, nu) in enumerate(WIDTHS):
        n = K**i
        require(rect._array(x[i], (n, ns)) and rect._array(v[i], (n, nu)),
                f'Complete finite arrival states and controls at layer {i}')


def eliminate(problem, x, v):
    """Backward elimination with a fixed root and the original terminal block."""
    _layout(x, v)
    update = [None]*len(WIDTHS)
    for i in range(DEPTH, -1, -1):
        ns, nu = WIDTHS[i]
        n = len(x[i])
        g, H = np.empty((n, nu)), np.empty((n, nu, ns))
        chunk = 84 if i == DEPTH else 10
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            sl = slice(start, stop)
            if i == DEPTH:
                a, b = problem.inner.block(x[i][sl], v[i][sl], None)
            else:
                # Even layer three needs the extended dynamics: its final
                # receipt is inherited, although its controls have width 32.
                child = [u[K*start:K*stop].reshape(stop-start, K, *u.shape[1:])
                         for u in (v[i+1], *update[i+1])]
                a, b = rect._block(problem, x[i][sl], v[i][sl], child, i == 0)
            require(rect._array(a, (stop-start, nu)) and rect._array(b, (stop-start, nu, ns)),
                    f'Complete finite Schur block at layer {i}')
            g[sl], H[sl] = a, b
        update[i] = g, H
    return update


def trial(problem, x, v, update, alpha):
    """Damp the affine correction once and feed actual state changes forward."""
    _layout(x, v)
    require(len(update) == len(WIDTHS) and isinstance(alpha, Real) and np.isfinite(alpha),
            'Finite step and one Schur update per arrival layer')
    xx, vv = [x[0]], []
    for i, (g, H) in enumerate(update):
        ns, nu = WIDTHS[i]
        n = len(x[i])
        require(rect._array(g, (n, nu)) and rect._array(H, (n, nu, ns)),
                f'Complete finite Schur update at layer {i}')
        u = v[i] + alpha*g
        if i:
            u += np.einsum('nas,ns->na', H, xx[i] - x[i])
        require(np.isfinite(u).all(), f'Finite arrival controls at layer {i}')
        vv.append(u)
        if i < DEPTH:
            y = problem.move(xx[i], problem.allocation(xx[i], u))
            require(rect._array(y, (n, K, WIDTHS[i+1][0])),
                    f'Complete trial successors at layer {i}')
            xx.append(y.reshape(x[i+1].shape))
    return xx, vv
