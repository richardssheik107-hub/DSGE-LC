"""Finite-horizon competitive compact market with nonnegative stocks.

Stocks and prices are levels in output, deviations in the internal state.
Solve the stock complementarity problem in the dual of a quadratic surplus
programme. All nodes at each level have the same conditional probability.
Endogeneity of the current plan and period-ahead forecasts is retained.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.lc_evidence.compact_market import SIGNS, Policy, dynamics


@dataclass
class Tree:
    levels: list
    states: list
    dual: list
    errors: np.ndarray
    count: int
    weight_min: float
    tail_min: np.ndarray

    @property
    def root(self):
        return self.levels[0][:, 0]


def _risk_coefficients(s, M, W, U):
    # Unconstrained tail only. Endogenous price risk on the tree is computed
    # from the sixteen business decisions at the following nodes.
    v = W @ (s.hedge * s.risk * (U[2] @ W))
    tilt = M - np.outer(v, U[1])
    c = -s.target * v
    f = U[2].copy()
    a = 1.0
    rows = []
    for _ in range(3):
        a += f @ c
        f = f @ tilt
        rows.append(np.r_[f, a])
    return np.stack(rows)


class InventoryTree:
    """Full 16-way tree with a free-inventory quadratic continuation value.

    depth counts transitions. Even leaves choose constrained stock. There
    is no artificial terminal sale. The unconstrained continuation is an
    approximation, not an infinite-horizon stockout solution.
    """

    def __init__(self, s, depth=3, scale=None, method="surplus"):
        if depth < 0 or depth > 4 or int(depth) != depth:
            raise ValueError("depth")
        if not (
            0 < s.beta < 1
            and 0 < s.survive <= 1
            and s.target > 0
            and s.hedge >= 0
            and s.risk >= 0
        ):
            raise ValueError("economic parameters")
        self.s = s
        self.depth = int(depth)
        p = Policy(s, method)
        m = np.ones(4) if scale is None else np.asarray(scale, float)
        if m.shape != (4,) or (m < 0).any() or not np.isfinite(m).all():
            raise ValueError("scale")
        self.U = p.U
        self.K = p.U[[0, 1, 3]]
        self.M = p.M
        self.W = p.W * m
        self.F = _risk_coefficients(s, self.M, self.W, self.U)
        self.A, self.B, _ = dynamics(s)
        self.innov = SIGNS @ self.W.T
        # Complete the square in d = [q,i,h'] - Kx. Hessian of the stage
        # objective including free quadratic continuation in deviation units.
        e = np.eye(3)
        qn = self.U[0] @ self.B
        pn = self.U[2] @ self.B
        J = np.stack(
            [
                s.slope * (e[0] - e[1])
                + (s.curvature + s.adjust + s.k) * e[0]
                + s.beta * s.adjust * (e[0] - qn),
                s.slope * (e[1] - e[0]) + s.carry * e[1] - s.beta * s.survive * pn,
                s.beta * s.k * (e[2] - qn),
            ]
        )
        if abs(J - J.T).max() > 1e-11 or np.linalg.eigvalsh(J)[0] <= 0:
            raise ValueError("nonconvex or inconsistent continuation")
        C = [e[1]]
        self.free_rows = [self.U[1]]
        self.free_innov = [np.zeros(1)]
        for _ in range(depth):
            C.append(self.free_rows[-1] @ self.B)
            self.free_rows.append(self.free_rows[-1] @ p.M)
        for j in range(1, depth + 1):
            self.free_innov.append(
                sum(
                    np.repeat(
                        np.tile(self.innov @ self.free_rows[i], 16 ** (j - 1 - i)),
                        16**i,
                    )
                    for i in range(j)
                )
            )
        self.hessian = J.copy()
        self.C = np.vstack(C)
        self.G = np.linalg.solve(J, self.C.T).T
        self.D = self.C @ self.G.T
        # Negative initial stocks form an exact candidate set only when
        # every dual inventory response has a nonnegative coefficient.
        if not np.all(self.D >= 0):
            raise ValueError("need full active set for this specification")
        self.factor = s.beta / 16
        # Upper spectral bound of the gradient in probability-discount
        # coordinates. For lag l the conditional averaging operator has norm
        # <=1. Include both factors beta**(l/2) and never square probabilities.
        sig = np.sqrt(np.diag(self.D) * s.beta ** np.arange(depth + 1))
        self.alpha = 1 / (sig.sum() ** 2)

    def _sparse(self, x):
        hits = []
        for j, constant in enumerate(self.free_innov):
            base = self.s.target + x @ self.free_rows[j]
            test = base[:, None] + constant
            k = np.flatnonzero(test.ravel() < 0.0)
            hits.append((k, test.ravel()[k]))
        return hits

    def _dual(self, x, tol):
        n = len(x)
        if not 0 < tol <= 1e-11:
            raise ValueError("dual tolerance")
        hits = self._sparse(x)
        ptr = np.cumsum([0] + [len(i[0]) for i in hits])
        size = ptr[-1]
        if not size:
            return hits, [a[1] for a in hits], 0
        y0 = np.concatenate([g for _, g in hits])
        ladders = []
        for j in range(self.depth):
            if ptr[j] == size:
                break
            chunks = []
            for l in range(j, self.depth + 1):
                if len(hits[l][0]):
                    chunks.append(
                        (
                            l - j,
                            slice(ptr[l], ptr[l + 1]),
                            hits[l][0] // (16 ** (l - j)),
                        )
                    )
            unique = {item[0] for item in chunks}
            if len(unique) == 1 and next(iter(unique)) == 0:
                ladders.append((j, [], 0))
                continue
            end = n * 16**j
            ladders.append((j, chunks, end))

        def stock(mu):
            y = y0 + self.D[0, 0] * mu
            for j, chunks, end in ladders:
                if not chunks:
                    continue
                vals = np.stack(
                    [
                        self.factor**k * np.bincount(ix, mu[at], minlength=end)
                        for k, at, ix in chunks
                    ]
                )
                r = [k for k, _, _ in chunks]
                mat = self.D[np.ix_(r, r)]
                if r[0] == 0:
                    mat[0, 0] = 0.0
                adj = mat @ vals
                for row, (_, at, ix) in zip(adj, chunks, strict=True):
                    y[at] += row[ix]
            return y

        mu = np.zeros_like(y0)
        z = mu
        for it in range(1, 501):
            # Projected descent concerns the dual, never a truncated physical
            # decision. Restart extrapolation periodically for stiff faces.
            b = np.maximum(0.0, z - self.alpha * stock(z))
            if it % 6 == 0 or it == 1:
                slack = stock(b)
                if abs(np.where(b > 0, slack, np.minimum(slack, 0.0))).max() < tol:
                    return (
                        hits,
                        [b[ptr[j] : ptr[j + 1]] for j in range(self.depth + 1)],
                        it,
                    )
            z = b + 0.52 * (b - mu) if it % 30 else b
            mu = b
        raise ArithmeticError(
            ("complementarity iteration", it, float(abs(np.minimum(b, stock(b))).max()))
        )

    def control(self, x, full=True, tol=4e-13):
        x = np.asarray(x, dtype=float).reshape(-1, 7)
        if not np.isfinite(x).all() or not len(x):
            raise ValueError("invalid root")
        hits, mu, it = self._dual(x, tol)
        d = []
        b = []
        for j in range(self.depth + 1 if full else 1):
            width = 16**j
            parts = []
            for l in range(j, self.depth + 1):
                part = np.bincount(
                    hits[l][0] // (16 ** (l - j)), mu[l], minlength=len(x) * width
                )
                parts.append(self.factor ** (l - j) * part)
            d.append(
                (np.stack(parts, axis=1) @ self.G[: len(parts)]).reshape(
                    len(x), width, 3
                )
            )
            b.append(parts[0].reshape(len(x), width))
        return d, b, it

    def apply(self, x):
        """Only the current controls, with full future constraints."""
        x = np.asarray(x, dtype=float).reshape(-1, 7)
        d, b, _ = self.control(x, False)
        v = x @ self.K.T + d[0][:, 0]
        self.bind(v, b[0][:, 0])
        return v

    def bind(self, v, mu):
        s = v[..., 1] + self.s.target
        if not np.isfinite(s).all() or np.max(np.abs(np.minimum(mu, s))) > 2e-11:
            raise ArithmeticError("KKT inventory")
        if np.any((mu > 0) & (np.abs(s) > 2e-11)) or not np.isfinite(mu).all():
            raise ArithmeticError("active stock equality before enforcing the face")
        # The binding equation is i=-target. Enforce the exact equality only
        # after the primal/dual test, avoiding spurious log changes at zero.
        v[..., 1][mu > 0] = -self.s.target

    def advance(self, x, v, eps):
        return x @ self.A.T + v @ self.B.T + eps @ self.W.T

    def solve(self, x, tol=4e-13):
        s = self.s
        x = np.asarray(x, dtype=float).reshape(-1, 7)
        n = len(x)
        d, dual, it = self.control(x, True, tol)
        states = [x[:, None, :]]
        levels = []
        for j in range(self.depth + 1):
            a = states[j]
            v = a @ self.K.T + d[j]
            self.bind(v, dual[j])
            q, i, h = np.moveaxis(v, -1, 0)
            p = a[..., 3] + a[..., 6] - s.slope * (q + s.survive * a[..., 1] - i)
            Y = np.empty(a.shape[:2] + (10,))
            Y[..., 0] = 1 + p
            Y[..., 1] = 1 + q
            Y[..., 2] = s.target + i
            Y[..., 3] = 1 + h
            Y[..., 4] = 1 - (1 - s.survive) * s.target + q + s.survive * a[..., 1] - i
            levels.append(Y)
            m = a @ self.A.T + v @ self.B.T
            if j < self.depth:
                states.append((m[:, :, None, :] + self.innov).reshape(n, -1, 7))
        errors = np.zeros(10)
        wmin = np.inf
        # Unconstrained successor policy following the last constrained layer.
        u1 = self.U[2] @ self.W
        exp = m @ self.U[2] + 1
        tilt = s.hedge * s.risk * levels[-1][..., 2]
        tail = m - (tilt[..., None] * (self.W @ u1))
        levels[-1][..., 5] = exp - tilt * (u1 @ u1)
        levels[-1][..., 6:8] = tail @ self.F[:2, :7].T + self.F[:2, 7]
        levels[-1][..., 8] = exp
        levels[-1][..., 9] = exp - levels[-1][..., 5]
        wmin = min(wmin, float(1 - np.max(tilt) * np.abs(u1).sum()))
        R = np.vstack(
            [self.U[[2, 0, 1, 3]], self.U[0] + s.survive * np.eye(7)[1] - self.U[1]]
        )
        tail_min = (
            (m.reshape(-1, 7) @ R.T).min(0)
            + [1, 1, s.target, 1, 1 - (1 - s.survive) * s.target]
            - abs(R @ self.W).sum(1)
        )
        for j in range(self.depth, -1, -1):
            a = states[j]
            Y = levels[j]
            if j < self.depth:
                children = levels[j + 1].reshape(n, 16**j, 16, 10)
                pe = children[..., 0].mean(2)
                qe = children[..., 1].mean(2)
                tilt = s.hedge * s.risk * Y[..., 2]
                g = 1 - tilt[..., None] * (children[..., 0] - pe[..., None])
                wmin = min(wmin, float(g.min()))
                errors[8] = max(errors[8], np.max(abs(g.mean(2) - 1)))
                for k, l in enumerate([0, 5, 6]):
                    Y[..., 5 + k] = (children[..., l] * g).mean(2)
                Y[..., 8] = pe
                Y[..., 9] = pe - Y[..., 5]
                var = children[..., 0].var(2)
            else:
                pe = exp
                qe = m @ self.U[0] + 1
                var = u1 @ u1
            p, q, i, h, use = (Y[..., k] for k in range(5))
            gl = (
                p
                + s.carry * (i - s.target)
                - (1 - s.beta * s.survive)
                - s.beta * s.survive * pe
            )
            checks = [
                q + s.survive * (a[..., 1] + s.target) - use - i,
                p
                - 1
                - a[..., 3]
                - a[..., 6]
                + s.slope * (use - 1 + (1 - s.survive) * s.target),
                p
                - 1
                - a[..., 4]
                - s.curvature * (q - 1)
                - s.adjust * (q - 1 - a[..., 0])
                - s.k * (q - 1 - a[..., 2])
                + s.beta * s.adjust * (qe - q),
                h - qe,
                gl - dual[j],
                np.minimum(gl, i),
                gl * i,
                Y[..., 9] - s.hedge * s.risk * i * var,
            ]
            errors[:8] = np.maximum(errors[:8], [np.max(abs(c)) for c in checks])
            errors[9] = max(errors[9], float(np.max(abs(np.minimum(i, 0)))))
        if (
            not np.isfinite(errors).all()
            or max(errors) > 1e-8
            or not all(np.isfinite(y).all() for y in levels)
        ):
            raise ArithmeticError(("raw", errors))
        return Tree(levels, states, dual, errors, it, wmin, tail_min)
