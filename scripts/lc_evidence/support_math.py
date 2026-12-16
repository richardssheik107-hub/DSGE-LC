"""Feasibility certificates for a finite linear response and measurement map."""

from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from model.dsge.linear_re import select_portfolio
from model.dsge.local_projection import LocalProjection

from . import finite_score as fs
from .record import read, require

SPEC = Path(__file__).with_name("support_scope.json")
PLAN = read(SPEC)


def direct(bank):
    """Build a second copy of the dated impulse operator by forward recursion."""
    m = LocalProjection()
    sol = select_portfolio(m)["solution"]
    G = sol["policy"]
    T = sol["transition"]
    H = np.vstack([G[4], G[0], G[5] - G[4], np.eye(m.ns)[1] * m.scale[1]])
    impact = np.diag(np.asarray(m.p.shock_scales) / m.scale[:4])
    raw = np.zeros((4, fs.T, fs.SHOCKS + m.ns))
    state = np.column_stack((np.zeros((m.ns, fs.SHOCKS)), np.eye(m.ns)))
    for t in range(fs.T):
        state[:4, 4 * t : 4 * (t + 1)] += impact
        raw[:, t] = H @ state
        state = T @ state
    raw[3] = fs.LINK[0] * raw[3] + fs.LINK[1] * raw[0]
    stacked = np.vstack([fs.DATES[k] @ v for k, v in zip(fs.LABELS, raw, strict=True)])
    reference = fs.observed(fs.raw_load(bank[fs.BASE]))
    gap = float(np.abs(stacked[:, : fs.SHOCKS] - reference[:, : fs.SHOCKS]).max())
    require(gap < 1e-11, "Finite loading map changed")
    return reference, stacked[:, fs.SHOCKS :], gap


def certify(y, K, R, groups):
    """Bound the smallest t for y = K u + R e + D c, |u| <= 1, |e| <= t.

    Any w with D.T @ w = 0 gives a lower bound
    (w.T y - ||K.T w||_1) / ||R.T w||_1. Box distance is only
    a necessary bound for the original discrete sign kernel. In particular a
    small value does not establish feasibility of any sign path.
    """
    n, p = K.shape
    q = R.shape[1]
    require(len(y) == n and R.shape[0] == n and np.isfinite(y).all(), "Inconsistent observation")
    D = np.eye(max(groups) + 1)[groups] if len(groups) else np.zeros((n, 0))
    g = D.shape[1]
    a = np.column_stack([K, R, D, np.zeros(n)])
    B = np.vstack([np.eye(q), -np.eye(q)])
    ub = np.column_stack([np.zeros((2 * q, p)), B, np.zeros((2 * q, g)), -np.ones(2 * q)])
    fit = linprog(
        np.r_[np.zeros(a.shape[1] - 1), 1.0],
        A_ub=ub,
        b_ub=np.zeros(2 * q),
        A_eq=a,
        b_eq=y,
        bounds=[(-1.0, 1.0)] * p + [(None, None)] * (q + g) + [(0.0, None)],
        method="highs-ds",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    require(fit.success, "Feasibility LP failed")
    # Repair floating point errors in the optimization variables only.
    # No states, signs, measurements or policy values are repaired.
    u = fit.x[:p]
    require(np.max(np.abs(u)) <= 1.0 + 1e-7, "Relaxed signs")
    u = u / np.maximum(1.0, np.abs(u))
    e = fit.x[p : p + q]
    adjust = D @ fit.x[p + q : -1]
    residual = y - K @ u - R @ e - adjust
    delta, _, rank, _ = np.linalg.lstsq(R, residual, rcond=None)
    require(rank == n, "Missing measurement direction")
    e = e + delta
    eps = float(np.max(abs(y - K @ u - R @ e - adjust)))
    upper = float(np.max(abs(e)))
    w = fit.eqlin.marginals.copy()
    if g:
        for j in np.unique(groups):
            mask = groups == j
            w[mask] -= np.mean(w[mask])
    den = float(np.sum(abs(R.T @ w)))
    if den > 1e-14:
        w = w / den
        lower = max(0.0, float(y @ w - np.sum(abs(K.T @ w))))
    else:
        w[:] = 0.0
        lower = 0.0
    dual = float(max(abs(D.T @ w), default=0.0))
    gap = abs(upper - lower)
    require(
        eps < 1.0e-9 and dual < 1.0e-9 and gap <= PLAN["certificate_tolerance"], "Primal and dual disagree"
    )
    return {"upper": upper, "lower": lower, "gap": gap, "residual": eps, "orthogonal": dual}, w


def labels():
    code = []
    period = []
    for label in fs.LABELS:
        for row in fs.DATES[label]:
            period.append(int(np.flatnonzero(row > 0).item()))
            code.append(label)
    return np.array(code), np.array(period)


def solve(y, A, Z, mask, mode):
    code, period = labels()
    y = y[mask]
    K = A[mask, : fs.SHOCKS]
    R = A[mask, fs.SHOCKS :]
    groups = []
    if mode != "fixed":
        K = np.column_stack([K, Z[mask] * PLAN["initial_box"]])
    if mode in ("means", "season"):
        d = np.array([list(fs.LABELS).index(k) for k in code[mask]])
        if mode == "season":
            d = 12 * d + period[mask] % 12
        groups = np.unique(d, return_inverse=True)[1]
    result, w = certify(y, K, R, groups)
    return dict(n=len(y), **result), w


def envelope(y, K, R):
    """Separate row tests. One row can use its own signs. This is a relaxation."""
    r = np.sum(abs(R), axis=1)
    k = np.sum(abs(K), axis=1)
    require(np.all(r > 0), "Empty noise row")
    needed = np.maximum(abs(y) - k, 0) / r
    return {
        "n": len(y),
        "without_noise": int(np.sum(needed > 1e-9)),
        "outside_box": int(np.sum(needed > PLAN["radius"] + 1e-9)),
        "worst": float(max(needed)),
        "median": float(np.median(needed)),
    }, needed
