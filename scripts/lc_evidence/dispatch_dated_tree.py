"""#699. Serial dated wrappers for the original four-step Schur correction."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import live_tree, live_continuation
from .record import require


FILES = [live_tree.DOC, Path(live_tree.__file__).resolve(), live_continuation.DOC,
         Path(live_continuation.__file__).resolve(), Path(__file__).resolve()]
DEPTH, K = 4, live_tree.K


class _BlockView:
    def __init__(self, dated, layer):
        self.dated, self.layer = dated, layer
        self.ns, self.nu = dated.t.ns, dated.t.nu
        self.next_allocation = layer

    def allocation(self, x, v):
        return self.dated._allocation(self.next_allocation, x, v)

    def move(self, x, z):
        # Tree.block allocates its parent, moves it, then allocates its children.
        with self.dated._context(self.layer):
            y = self.dated.t.move(x, z)
        self.next_allocation = self.layer + 1
        return y

    def equations(self, x, z, children, scaled):
        with self.dated._context(self.layer):
            return self.dated.t.equations(x, z, children, scaled)

    def residual(self, x, v):
        with self.dated._context(self.layer):
            return self.dated.t.residual(x, v)


class Dated:
    """Run a dated tree while leaving the caller's tree and terminal rule intact."""

    def __init__(self, t, j, install):
        require(type(j) is int and j in (1, 2) and callable(install), 'Registered target layer and installer')
        self.t, self.j, self.install = t, j, install

    def _context(self, layer):
        return self.install(self.t, layer, self.j)

    def _allocation(self, layer, x, v):
        with self._context(layer):
            return self.t.allocation(x, v)

    def _next(self, layer, x, v):
        with self._context(layer):
            return self.t.move(x, self.t.allocation(x, v)).reshape(-1, self.t.ns)

    def _init(self, x0, v):
        x = [x0]
        for layer, u in enumerate(v[:-1]):
            x.append(self._next(layer, x[-1], u))
        return x, v

    def eliminate(self, x, v):
        update = [None] * len(v)
        for layer in range(DEPTH, -1, -1):
            n = len(v[layer])
            terminal = layer == DEPTH
            g, H = np.empty_like(v[layer]), np.empty((n, self.t.nu, self.t.ns))
            chunk = 84 if terminal else 10
            for start in range(0, n, chunk):
                stop = min(start + chunk, n)
                sl = slice(start, stop)
                child = None if terminal else [
                    a[start*K:stop*K].reshape(stop-start, K, *a.shape[1:])
                    for a in (v[layer+1], *update[layer+1])]
                view = _BlockView(self, layer)
                g[sl], H[sl] = live_tree.Tree.block(view, x[layer][sl], v[layer][sl], child)
            update[layer] = g, H
        return update

    def trial(self, x, v, update, alpha):
        xx, vv = [x[0]], []
        for layer, (g, H) in enumerate(update):
            u = v[layer] + alpha*g + np.einsum('nas,ns->na', H, xx[-1]-x[layer])
            vv.append(u)
            if layer < DEPTH:
                xx.append(self._next(layer, xx[-1], u))
        return xx, vv

    def measure(self, x, v):
        """Apply the original raw, scaled and merit tests to the dated equations."""
        require(len(x) == len(v) == DEPTH + 1, 'Four dynamic levels and one terminal level')
        unscaled, normalized, merit = [], [], []
        for layer, (a, u) in enumerate(zip(x, v, strict=True)):
            raw = actual = criterion = 0.
            terminal = layer == DEPTH
            step = 2048 if terminal else 192
            for start in range(0, len(u), step):
                sl = slice(start, start+step)
                if terminal:
                    with self._context(layer):
                        e = self.t.residual(a[sl], u[sl])
                    r = e.copy()
                    r[:, 1] *= self.t.m.c0.wage
                    r[:, 2] *= self.t.m.c0.output
                else:
                    z = self._allocation(layer, a[sl], u[sl])
                    children = slice(start*K, (start+step)*K)
                    later = self._allocation(layer+1, x[layer+1][children], v[layer+1][children])
                    with self._context(layer):
                        e = self.t.equations(a[sl], z, later, True)
                        r = self.t.equations(a[sl], z, later, False)
                require(np.isfinite(e).all() and np.isfinite(r).all(), 'Finite step')
                actual = max(actual, float(abs(e).max()))
                raw = max(raw, float(abs(r).max()))
                if not terminal:
                    e[:, 11:13] /= self.t.adjust
                criterion = max(criterion, float(abs(e).max()), raw)
            unscaled.append(raw)
            normalized.append(actual)
            merit.append(criterion)
        return dict(raw=unscaled, score=normalized, limit=max(*unscaled, *normalized), merit=max(merit))

    def correct(self, x0, v):
        """Return dated states, controls and the original continuation trace."""
        opening = np.asarray(x0)
        prior = [np.asarray(u) for u in v]
        require(opening.shape in ((self.t.ns,), (1, self.t.ns)) and opening.dtype.kind in 'fiu'
                and np.isfinite(opening).all(), 'One finite real opening state')
        require(len(prior) == DEPTH+1 and all(u.shape == (K**layer, self.t.nu) and u.dtype.kind in 'fiu'
                and np.isfinite(u).all() for layer, u in enumerate(prior)), 'Complete seed on the original tree')
        opening = opening.reshape(1, self.t.ns).astype(float)
        prior = [u.astype(float, copy=False) for u in prior]
        run = SimpleNamespace(init=lambda depth, seed: self._init(opening, seed), measure=self.measure,
                              eliminate=self.eliminate, trial=self.trial, id=self.t.id, lam=self.t.lam)
        x, v = live_continuation.Continuation.correct(run, DEPTH, prior)
        return x, v, run.trace
