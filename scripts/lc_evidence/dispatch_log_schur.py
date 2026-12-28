"""#693. Log-financier-bond row for the serial Schur step only."""

from pathlib import Path

import numpy as np

from . import live_tree
from .record import require


FILES = [Path(live_tree.__file__).resolve(), Path(__file__).resolve()]
F_ROW = 9
F_OWNER = 3


def _log_euler(price, current, future, weights, beta, gamma):
    require(all(np.isfinite(a).all() and (a.real > 0.).all() for a in (price, current, future)),
            'Positive finite financier consumption and bond prices')
    with np.errstate(over='raise', invalid='raise', divide='raise', under='ignore'):
        terms = (np.log(beta) + np.log(weights)[None, :]
                 + gamma * (np.log(current)[:, None] - np.log(future)))
        # The real offset cancels, leaving the imaginary perturbation in the
        # complex exponential and logarithm, including the child affine column.
        offset = terms.real.max(axis=1, keepdims=True)
        mass = np.exp(terms - offset).sum(axis=1)
        require(np.isfinite(mass).all() and (mass.real > 0.).all(), 'Positive centered financier discount mass')
        value = np.log(price) - (offset[:, 0] + np.log(mass))
    require(np.isfinite(value).all(), 'Finite log financier bond row')
    return value


class SchurView:
    """Compute a log-row Newton direction without installing it on the original tree."""

    def __init__(self, t):
        require(t.ns == 27 and t.nu == 32 and type(t).block is live_tree.Tree.block and 'block' not in vars(t),
                'Canonical 27-state 32-control Schur blocks')
        self._tree = t
        weights = np.asarray(t.prob)
        self._beta, self._gamma = t.m.p.beta, t.m.p.gamma[F_OWNER]
        require(weights.shape == (live_tree.K,) and weights.dtype.kind in 'fiu' and np.isfinite(weights).all()
                and (weights > 0.).all() and abs(float(weights.sum()) - 1.) <= 1.e-15
                and np.isfinite([self._beta, self._gamma]).all() and self._beta > 0. and self._gamma > 0.,
                'Original probability and financier discount parameters')
        self._weights = weights.copy()

    def __getattr__(self, name):
        return getattr(self._tree, name)

    def equations(self, x, z, future, scaled):
        n = len(x)
        price = np.asarray(z['bond_price'])
        current, later = np.asarray(z['consumption']), np.asarray(future['consumption'])
        require(price.shape == (n,) and current.shape == (n, 4) and later.shape == (n * live_tree.K, 4),
                'One financier consumption per original parent and child')
        value = _log_euler(price, current[:, F_OWNER], later[:, F_OWNER].reshape(n, live_tree.K),
                           self._weights, self._beta, self._gamma)
        canonical = self._tree.equations(x, z, future, scaled)
        require(canonical.shape == (n, self.nu), 'Original dynamic equations')
        row = np.array(canonical, dtype=np.result_type(canonical, value), copy=True)
        row[:, F_ROW] = value
        return row

    def block(self, x, v, child):
        if child is None:
            return self._tree.block(x, v, None)
        return live_tree.Tree.block(self, x, v, child)

    def eliminate(self, x, v):
        """Return the canonical layer updates built with the trial dynamic row."""
        return live_tree.Tree.eliminate(self, x, v)
