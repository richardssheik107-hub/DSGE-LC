"""Monthly competitive benchmark. All inputs are normalized scenarios."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.linalg import solve_discrete_are

SIGNS = np.array(list(product((-1.0, 1.0), repeat=4)))
I = np.eye(7)
LAG_Q, LAG_S, PLAN, Z, COST, NEWS, SPOT = I


@dataclass(frozen=True)
class Specification:
    rho: float = 0.8
    k: float = 1.0
    target: float = 0.4
    demand: float = 0.04
    material: float = 0.035
    release: float = 1.0
    cost_rho: float = 0.6
    beta: float = 0.99
    survive: float = 0.99
    slope: float = 1.0
    curvature: float = 1.0
    adjust: float = 0.5
    carry: float = 0.5
    hedge: float = 0.5
    risk: float = 1.0


def dynamics(s):
    # q[-1], i[-1], H, z, c, n, u. The newly announced n is paid once.
    A = np.zeros((7, 7))
    A[3] = s.rho * Z + s.release * NEWS
    A[4] = s.cost_rho * COST
    B = I[:3].T
    W = I[3:].T * np.array([s.demand, s.material, s.demand / 4, s.demand / 2])
    return A, B, W


def bellman(s):
    # Reconstruct competitive allocation by discounted surplus maximization.
    A, B, _ = dynamics(s)
    lq, ls, h, z, c, _, u, q, i, _ = np.eye(10)
    d = q + s.survive * ls - i
    J = sum(
        w * np.outer(v, v)
        for w, v in (
            (s.slope, d),
            (s.curvature, q),
            (s.adjust, q - lq),
            (s.k, q - h),
            (s.carry, i),
        )
    )
    J += np.outer(c, q) + np.outer(q, c) - np.outer(d, z + u) - np.outer(z + u, d)
    P = solve_discrete_are(
        np.sqrt(s.beta) * A, np.sqrt(s.beta) * B, J[:7, :7], J[7:, 7:], s=J[:7, 7:]
    )
    curvature = J[7:, 7:] + s.beta * B.T @ P @ B
    if np.linalg.eigvalsh(curvature).min() <= 0:
        raise ArithmeticError("nonpositive control curvature")
    return -np.linalg.solve(curvature, J[7:, :7] + s.beta * B.T @ P @ A)


def raw(s, K):
    q, i, hn = K
    p = Z + SPOT - s.slope * (q + s.survive * LAG_S - i)
    return np.array([q, i, p, hn])


def iterate(s):
    # Independent backward recursion on the producer and storage conditions.
    A, B, _ = dynamics(s)
    q1, p1 = np.zeros((2, 7))
    for it in range(1, 2001):

        def system(x, v, q1=q1, p1=p1):
            q, i, p, hn = v
            future = A @ x + B @ np.array([q, i, hn])
            eq = q1 @ future
            return np.array(
                [
                    p
                    - x[4]
                    - s.curvature * q
                    - s.adjust * (q - x[0])
                    - s.k * (q - x[2])
                    + s.beta * s.adjust * (eq - q),
                    p + s.carry * i - s.beta * s.survive * (p1 @ future),
                    p - x[3] - x[6] + s.slope * (q + s.survive * x[1] - i),
                    hn - eq,
                ]
            )

        D = system(np.zeros((7, 4)), np.eye(4))
        U = -np.linalg.solve(D, system(I, np.zeros((4, 7))))
        if np.max(np.abs(U[[0, 2]] - np.stack((q1, p1)))) < 2e-14:
            return U[[0, 1, 3]], it
        q1, p1 = U[[0, 2]]
    raise ArithmeticError("backward recursion did not converge")


class Policy:
    def __init__(self, s, method="surplus"):
        self.s = s
        A, B, self.W = dynamics(s)
        if method == "surplus":
            K = bellman(s)
        elif method == "euler":
            K, self.iterations = iterate(s)
        else:
            raise ValueError(method)
        self.M = A + B @ K
        self.U = raw(s, K)
        self.radius = float(max(abs(np.linalg.eigvals(self.M))))
        if self.radius >= 1:
            raise ArithmeticError("unstable")
        # Segmented intermediary with mean-variance pricing of the delivery
        # risk it absorbs. Longer maturities are infinitesimal quotations.
        self.exposure = self.U[2] @ self.W
        self.theta = s.risk * s.hedge * self.exposure
        self.tilt = self.M - np.outer(self.W @ self.theta, self.U[1])
        self.offset = -self.W @ self.theta * s.target
        self.F = np.empty((3, 7))
        self.constant = np.empty(3)
        row, intercept = self.U[2], 1.0
        for h in range(3):
            intercept += row @ self.offset
            row = row @ self.tilt
            self.F[h], self.constant[h] = row, intercept

    def step(self, x, eps):
        return x @ self.M.T + eps @ self.W.T

    def prices(self, x):
        return x @ self.F.T + self.constant

    def levels(self, x):
        q, i, p, hn = np.moveaxis(x @ self.U.T, -1, 0)
        a, s0 = self.s.survive, self.s.target
        ep = 1 + x @ (self.U[2] @ self.M)
        f = self.prices(x)
        # P,Q,S,H(next),physical use,F1,F2,F3,E P',premium
        return np.concatenate(
            (
                np.stack(
                    [
                        1 + p,
                        1 + q,
                        s0 + i,
                        1 + hn,
                        1 - (1 - a) * s0 + q + a * x[..., 1] - i,
                    ],
                    axis=-1,
                ),
                f,
                np.stack([ep, ep - f[..., 0]], axis=-1),
            ),
            axis=-1,
        )

    def check(self, x):
        # Direct 16-way physical and risk-adjusted expectations.
        x = np.asarray(x).reshape(-1, 7)
        s = self.s
        price, output, stock, hn, use, f1, f2, f3, ep, rp = self.levels(x).T
        nx = self.step(x[:, None, :], SIGNS)
        v = self.levels(nx)
        pe, qe = v[:, :, :2].mean(axis=1).T
        pold, iold, h = 1 + x[:, 0], s.target + x[:, 1], 1 + x[:, 2]
        z = 1 + x[:, 3] + x[:, 6]
        g = 1 - s.risk * s.hedge * stock[:, None] * (v[:, :, 0] - pe[:, None])
        if g.min() <= 0 or min(v[:, :, :8].min(), self.levels(x)[:, :8].min()) <= 0:
            raise ArithmeticError("outside the admissible set")
        rhs = (v[:, :, [0, 5, 6]] * g[:, :, None]).mean(axis=1)
        errors = np.column_stack(
            [
                output + s.survive * iold - use - stock,
                price - z + s.slope * (use - 1 + (1 - s.survive) * s.target),
                price
                - (1 + x[:, 4] + s.curvature * (output - 1))
                - s.adjust * (output - pold)
                - s.k * (output - h)
                + s.beta * s.adjust * (qe - output),
                price
                + s.carry * (stock - s.target)
                - (1 - s.beta * s.survive)
                - s.beta * s.survive * pe,
                hn - qe,
                ep - pe,
                rp - s.hedge * stock * s.risk * v[:, :, 0].var(axis=1),
                np.stack([f1, f2, f3], axis=1) - rhs,
                g.mean(axis=1) - 1,
            ]
        )
        return np.max(np.abs(errors), axis=0)

    def support(self):
        # For every innovation string from the centre. Bound the remainder in
        # blocks after finding a power with strictly contractive infinity norm.
        s = self.s
        R = np.vstack(
            (
                self.U[2],
                self.U[0],
                self.U[1],
                self.U[3],
                self.U[0] + s.survive * LAG_S - self.U[1],
                self.F,
            )
        )
        centre = self.levels(np.zeros(7))[:8]
        A, block = I.copy(), 0.0
        for n in range(1, 1001):
            block += np.linalg.norm(A @ self.W, np.inf)
            A = A @ self.M
            if np.linalg.norm(A, np.inf) < 0.5:
                break
        else:
            raise ArithmeticError("no contraction certificate")
        geom = block / (1 - np.linalg.norm(A, np.inf))
        tail = R.copy()
        width = np.zeros(len(R))
        for _ in range(256):
            width += np.abs(tail @ self.W).sum(axis=1)
            tail = tail @ self.M
        width += np.abs(tail).sum(axis=1) * geom
        minimum = centre - width
        kernel = 1 - np.abs(self.theta).sum() * (centre[2] + width[2])
        if min(minimum.min(), kernel) <= 0:
            raise ArithmeticError(("nonpositive bound", minimum, kernel))
        return {
            "minimum": minimum.tolist(),
            "maximum": (centre + width).tolist(),
            "kernel_min": float(kernel),
            "block": n,
            "tail_bound": float(np.linalg.norm(tail, np.inf) * geom),
        }
