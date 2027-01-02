"""Conditional stock feasibility for the compact model. No raw records bundled."""

from itertools import combinations

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from .compact_market import Policy


def change_matrix(n=55):
    """De-mean first differences after removing trend and annual harmonic."""
    t = np.arange(n, dtype=float)
    X = np.column_stack(
        [np.ones(n), t - t.mean(), np.sin(np.pi * t / 6), np.cos(np.pi * t / 6)]
    )
    M = np.eye(n) - X @ np.linalg.pinv(X)
    return (np.eye(n - 1) - np.ones((n - 1, n - 1)) / (n - 1)) @ np.diff(M, axis=0)


def components(policy: Policy, n=55):
    """Expected finite-window covariance for each orthogonal shock.

    Physical quantities are affine in the primitive shocks. P and Q deviations
    approximate log levels only to first order. No quote moments enter here.
    """
    H = policy.U[[2, 0]]
    L = change_matrix(n)
    B = L.T @ L / (n - 2)
    out = []
    for w in policy.W.T:
        V = solve_discrete_lyapunov(policy.M, np.outer(w, w))
        cov = np.trace(B) * (H @ V @ H.T)
        for lag in range(1, n):
            V = policy.M @ V
            term = H @ V @ H.T
            cov += B.trace(offset=lag) * (term + term.T)
        out.append(cov)
    return np.array(out)


def stock_test(policy: Policy, target, n=55, steps=256):
    """Minimize the adverse stock movement over all exact variance matches.

    This is an exclusion test conditional on fixed physical coefficients.
    Existence of a match that is not excluded does not establish feasibility.
    """
    if n < 8 or steps < 1:
        raise ValueError("invalid horizon")
    target = np.asarray(target, dtype=float)
    if target.shape != (2, 2) or not np.isfinite(target).all():
        raise ValueError("expected a finite 2 by 2 covariance")
    if (
        not np.allclose(target, target.T, atol=1e-12, rtol=0)
        or np.linalg.eigvalsh(target).min() < -1e-12
    ):
        raise ValueError("target must be symmetric positive semidefinite")
    C = components(policy, n)
    v = C[:, 0, 0]
    if np.any(v <= 0):
        raise ValueError("requires four active price channels")
    A = C[:, [0, 1, 0], [0, 1, 1]].T / v
    b = target[[0, 1, 0], [0, 1, 1]]
    # Nonnegative shares sum to the price variance, hence a compact polytope.
    # With three equations an extreme point uses at most three channels.
    scales = []
    for idx in combinations(range(4), 3):
        matrix = A[:, idx]
        if np.linalg.cond(matrix) >= 1e5:
            raise ArithmeticError("ill-conditioned vertex, no certificate")
        z = np.zeros(4)
        z[list(idx)] = np.linalg.solve(matrix, b)
        if z.min() < -1e-12:
            continue
        z = np.maximum(z, 0.0)
        if np.max(np.abs(A @ z - b)) > 1e-10:
            raise ArithmeticError("vertex residual")
        scales.append(np.sqrt(z / v))
    if not scales:
        return {"matches": False}
    scales = np.array(scales)
    move = policy.U[1]
    coeff = []
    for _ in range(steps):
        coeff.append(move @ policy.W)
        move = move @ policy.M
    coeff = np.array(coeff)
    widths = np.cumsum(np.abs(coeff), axis=0) @ scales.T
    # The width is concave in the variance shares, so the minimum is at a vertex.
    worst = widths.min(axis=1)
    exclude = np.flatnonzero(worst > policy.s.target + 1e-8)
    result = {
        "matches": True,
        "vertices": scales,
        "minimum_width": worst,
        "first_exclusion": None,
    }
    if len(exclude):
        h = int(exclude[0]) + 1
        path = np.where(coeff[:h][::-1] > 0, -1.0, 1.0)
        states = np.zeros((len(scales), 7))
        for eps in path:
            states = states @ policy.M.T + (eps * scales) @ policy.W.T
        stock = policy.s.target + states @ policy.U[1]
        if abs(stock.max() + worst[h - 1] - policy.s.target) > 1e-10:
            raise ArithmeticError("adverse path replay")
        result.update(first_exclusion=h, path=path, final_vertex_stock=stock)
    return result
