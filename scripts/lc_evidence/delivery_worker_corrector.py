"""#597. One original Schur correction to a frozen scaled-residual target."""
from pathlib import Path

import numpy as np

from . import live_tree
from .record import ROOT, require


REG = ROOT/'references/lc_evidence_delivery_worker_corrector_20261226.json'
FILES = list(dict.fromkeys([*live_tree.FILES, REG, Path(__file__).resolve()]))
DEPTH = 4


class _Block:
    def __init__(self, tree, offset):
        self.tree = tree
        self.ns, self.nu = tree.ns, tree.nu
        self.offset = offset

    def __getattr__(self, name):
        return getattr(self.tree, name)

    def _shift(self, scaled):
        n = len(self.offset)
        width = self.ns+self.nu+1
        # Tree.block reads this real column as RHS and uses every imaginary column.
        out = np.array(scaled, copy=True, order='C')
        out.reshape(n, width, self.nu).real[:, -1] -= self.offset
        return out

    def residual(self, state, policy):
        return self._shift(self.tree.residual(state, policy))

    def equations(self, state, current, future, scaled):
        return self._shift(self.tree.equations(state, current, future, scaled))


def _array(rows, shape, kinds):
    return (isinstance(rows, np.ndarray) and rows.shape == shape and rows.dtype.kind in kinds
            and np.isfinite(rows).all())


def correction(t, x, v, target):
    """Return one Newton update for R-scaled minus target without modifying t."""
    require((t.ns, t.nu) == (27, 32) and len(x) == len(v) == len(target) == DEPTH+1,
            'Original four-step state, policy and target layout')
    k = live_tree.K
    for j, (a, u, offset) in enumerate(zip(x, v, target, strict=True)):
        n = k**j
        require(_array(a, (n, t.ns), 'f') and _array(u, (n, t.nu), 'f')
                and _array(offset, (n, t.nu), 'fiu'), 'Finite real state, policy and target rows')
    update = [None]*(DEPTH+1)
    for j in range(DEPTH, -1, -1):
        n = len(v[j])
        g = np.empty_like(v[j])
        H = np.empty((n, t.nu, t.ns))
        chunk = 84 if j == DEPTH else 10
        for start in range(0, n, chunk):
            stop = min(n, start+chunk)
            sl = slice(start, stop)
            child = None
            if j < DEPTH:
                child = [w[k*start:k*stop].reshape(stop-start, k, *w.shape[1:])
                         for w in (v[j+1], *update[j+1])]
            block = _Block(t, target[j][sl])
            g[sl], H[sl] = live_tree.Tree.block(block, x[j][sl], v[j][sl], child)
        update[j] = g, H
    return update
