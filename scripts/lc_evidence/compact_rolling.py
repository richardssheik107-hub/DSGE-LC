"""Sparse exact finite tree solver and rolling validation at rare stockouts."""

import numpy as np

from .compact_obstacle import InventoryTree


class RollingStock:
    """Exploit signs of the Green kernel, never select branches by outcomes."""

    def __init__(self, s, scale, H=8, method="surplus", width=0.0148):
        base = InventoryTree(s, 3, scale, method)
        self.s = s
        self.K, self.U = base.K, base.U
        self.W, self.M, self.A, self.B = base.W, base.M, base.A, base.B
        self.F, self.innov = base.F, base.innov
        self.advance, self.bind = base.advance, base.bind
        self.factor = base.factor
        if H != int(H) or not np.isfinite(width) or width <= 0 or width > 0.02:
            raise ValueError("width or horizon")
        H = int(H)
        if not 1 <= H <= 8:
            raise ValueError("unverified lag kernel")
        self.depth = H
        self.width = width
        self.impulse = np.stack(
            [self.U[1] @ np.linalg.matrix_power(self.M, j) for j in range(H + 4)]
        )
        self.radius = np.r_[0.0, np.cumsum(np.abs(self.impulse @ self.W).sum(1))][:-1]
        self.sensitivity = np.vstack((np.eye(3)[1], self.impulse[:H] @ self.B))
        G = np.linalg.solve(base.hessian, self.sensitivity.T).T
        self.gram = self.sensitivity @ G.T
        if not np.all(self.gram > 1e-10):
            raise ValueError("nonpositive kernel, need alternate method")
        self.response = G
        self.meanpower = self.factor ** np.arange(H + 1)
        self.suffix = []
        address = np.zeros(1, np.int64)
        penalty = np.zeros(1)
        # Newest shock first. All other 16^j paths exceed the admissible
        # free-stock deficit even at the worst admissible initial condition.
        for j in range(H + 1):
            order = np.argsort(penalty)
            self.suffix.append((address[order], penalty[order]))
            if len(order) > 200000:
                raise ValueError("not a rare event, use the dense tree")
            cost = self.innov @ self.impulse[j]
            if j < H:
                changes = penalty[:, None] + (cost - cost.min())[None, :]
                i, k = np.where(changes <= width + 2e-13)
                address = address[i] + 16**j * k
                penalty = changes[i, k]
        self.maximum_nodes = [len(a) for a, _ in self.suffix]

    def lower(self, x, extra=0):
        d = self.depth + 1 + extra
        return self.s.target + x @ self.impulse[:d].T - self.radius[:d]

    def _batch(self, lo):
        n, h = lo.shape
        if lo.min() < -self.width + 1.0e-12:
            raise ArithmeticError("outside proven width")
        roots = []
        addresses = []
        deps = []
        vals = []
        for j, (patterns, costs) in enumerate(self.suffix):
            stop = np.searchsorted(costs, -lo[:, j], side="right")
            m = int(stop.sum())
            if m:
                rows = np.repeat(np.arange(n), stop)
                sub = np.arange(m) - (np.cumsum(stop) - stop)[rows]
                roots.append(rows)
                deps.append(np.full(m, j, np.int64))
                addresses.append(patterns[sub])
                vals.append(lo[rows, j] + costs[sub])
        if not roots:
            return np.zeros((n, 3)), np.zeros((n, 4))
        r, addr, dep, y = [np.concatenate(v) for v in (roots, addresses, deps, vals)]
        selectors = []
        for k in range(int(dep.max())):
            start = np.searchsorted(dep, k)
            lag = dep[start:] - k
            node = r[start:] * (16**k) + addr[start:] // (16**lag)
            unique, ix = np.unique(node, return_inverse=True)
            size = int(lag.max() + 1)
            labels = ix * size + lag
            D = self.gram[:size, :size].copy()
            D[0, 0] = 0.0
            selectors.append(
                (start, labels, self.meanpower[lag], size, len(unique) * size, D)
            )
        c = self.gram[0, 0]
        mu = -y / c
        for it in range(1, 501):
            q = y + c * mu
            for start, idx, w, d, length, D in selectors:
                m = np.bincount(idx, w * mu[start:], minlength=length)
                q[start:] += (m.reshape(-1, d) @ D.T).ravel()[idx]
            residual = np.where(mu > 0, q, np.minimum(q, 0.0))
            if np.max(abs(residual)) < 2e-14:
                break
            mu = np.maximum(0.0, mu - q / c)
        else:
            raise ArithmeticError("dual failed")
        result = np.zeros((n, 4))
        result[r[dep == 0], 0] = mu[dep == 0]
        result[:, 1] = np.bincount(r, minlength=n)
        result[:, 2] = np.where(result[:, 1] > 0, it, 0)
        np.maximum.at(result[:, 3], r, abs(residual))
        value = np.bincount(
            r * h + dep, self.meanpower[dep] * mu, minlength=n * h
        ).reshape(n, h)
        return value @ self.response, result

    def physical(self, x):
        x = np.asarray(x, float).reshape(-1, 7)
        if len(x) == 0 or not np.isfinite(x).all():
            raise ValueError("states")
        lo = self.lower(x)
        v = x @ self.K.T
        stats = np.zeros((len(x), 4))
        sel = np.flatnonzero(lo.min(axis=1) < 0)
        for j in range(0, len(sel), 96):
            i = sel[j : j + 96]
            d, stats[i] = self._batch(lo[i])
            v[i] += d
        self.bind(v, stats[:, 0])
        q, i, h = v.T
        change = q + self.s.survive * x[:, 1] - i
        P = 1 + x[:, 3] + x[:, 6] - self.s.slope * change
        y = np.stack(
            [
                P,
                1 + q,
                self.s.target + i,
                1 + h,
                1 - (1 - self.s.survive) * self.s.target + change,
            ],
            axis=1,
        )
        return y, v, stats

    def quote(self, x):
        # Exact no-binding branch shortcut over every addressing of the
        # following three maturities, including their own rolling horizons.
        x = np.asarray(x, float).reshape(-1, 7)
        s = self.s
        y, v, details = self.physical(x)
        out = np.zeros((len(x), 10))
        out[:, :5] = y
        out[:, 5:8] = x @ self.F[:, :7].T + self.F[:, 7]
        out[:, 8] = 1 + x @ (self.U[2] @ self.M)
        rare = np.flatnonzero(self.lower(x, 3).min(1) < 0.0)
        gmin = 1 - s.risk * s.hedge * y[:, 2] * abs(self.U[2] @ self.W).sum()
        for start in range(0, len(rare), 8):
            idx = rare[start : start + 8]
            cur = x[idx]
            t = v[idx]
            yy = y[idx]
            cache = []
            for j in range(3):
                nextstate = (cur @ self.A.T + t @ self.B.T)[:, None, :] + self.innov
                cur = nextstate.reshape(-1, 7)
                nw, t, _ = self.physical(cur)
                future = nw[:, 0].reshape(-1, 16)
                mu = future.mean(1)
                g = 1 - s.risk * s.hedge * yy[:, 2, None] * (future - mu[:, None])
                if j == 0:
                    out[idx, 8] = mu
                    gmin[idx] = g.min(1)
                if g.min() <= 0 or np.max(abs(g.mean(1) - 1)) > 1e-12:
                    raise ArithmeticError("risk weights")
                cache.append((future, g))
                yy = nw
            prices = None
            for spot, g in reversed(cache):
                Y = (
                    spot[..., None]
                    if prices is None
                    else np.concatenate(
                        (spot[..., None], prices.reshape(len(spot), 16, -1)), axis=2
                    )
                )
                prices = (Y * g[..., None]).mean(1)
            out[idx, 5:8] = prices
        out[:, 9] = out[:, 8] - out[:, 5]
        if (gmin <= 0).any() or not np.isfinite(out).all():
            raise ArithmeticError("invalid conditional kernel or price")
        return out, v, details, gmin

    def verify(self, x):
        """Evaluate all sixteen immediate new decisions from the same policy."""
        x = np.asarray(x, float).reshape(-1, 7)
        Y, v, stats, gmin = self.quote(x)
        s = self.s
        kids = ((x @ self.A.T + v @ self.B.T)[:, None, :] + self.innov).reshape(-1, 7)
        joint = self.quote(kids)[0].reshape(len(x), 16, 10)
        P, Q, S, H, U = Y[:, :5].T
        pe = joint[..., 0].mean(1)
        qe = joint[..., 1].mean(1)
        g = 1 - s.risk * s.hedge * S[:, None] * (joint[..., 0] - pe[:, None])
        gl = (
            P
            + s.carry * (S - s.target)
            - (1 - s.beta * s.survive)
            - s.beta * s.survive * pe
        )
        rows = np.column_stack(
            [
                Q + s.survive * (x[:, 1] + s.target) - S - U,
                P
                - 1
                - x[:, 3]
                - x[:, 6]
                + s.slope * (U - 1 + (1 - s.survive) * s.target),
                P
                - 1
                - x[:, 4]
                - s.curvature * (Q - 1)
                - s.adjust * (Q - 1 - x[:, 0])
                - s.k * (Q - 1 - x[:, 2])
                + s.beta * s.adjust * (qe - Q),
                H - qe,
                gl - stats[:, 0],
                np.minimum(gl, S),
                gl * S,
                Y[:, 5:8] - (joint[..., [0, 5, 6]] * g[..., None]).mean(1),
                pe - Y[:, 8],
                Y[:, 9] - s.hedge * s.risk * S * joint[..., 0].var(1),
                g.mean(1) - 1,
            ]
        )
        positive = [0, 1, 3, 4, 5, 6, 7]
        if (
            gmin.min() <= 0
            or min(Y[:, positive].min(), joint[..., positive].min()) <= 0
            or min(Y[:, 2].min(), joint[..., 2].min()) < -1e-11
            or not np.isfinite(rows).all()
        ):
            raise ArithmeticError("economic failure")
        return rows, Y, stats
