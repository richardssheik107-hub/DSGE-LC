"""Joint revaluation of two maturities with one normalized pricing kernel.

Current branch spot levels are fixed. A box of future traded quotes is an
outer relaxation, so feasibility is not sufficient for optimal trading.
"""

import numpy as np
from scipy.optimize import linprog


def restriction(spot, exits, selected, observed, movement, near=None, basis=None):
    """Return M such that nonnegative w, sum(w)=1 and Mw<=0 are necessary.

    At a fixed w the smallest ratio of the selected quote to the entry
    value uses the lower endpoint on the realized branch, upper elsewhere.
    The largest ratio uses the opposite choice. Different contracts may
    take different endpoints, but the same weight enters each ratio.
    """
    P, U, R = (np.asarray(v, dtype=float) for v in (spot, exits, observed))
    if (
        P.ndim != 1
        or len(P) < 2
        or U.shape != (len(P), 2)
        or R.shape != (2,)
        or not isinstance(selected, (int, np.integer))
        or not 0 <= selected < len(P)
        or not all(np.isfinite(v).all() for v in (P, U, R, movement))
        or min(P.min(), U.min()) <= 0
        or not 0 <= movement <= 3
    ):
        raise ValueError("invalid price experiment")
    lo = U * np.exp(-movement)
    hi = U * np.exp(movement)
    if basis is not None:
        if not np.isfinite(basis):
            raise ValueError("invalid basis")
        a, b = basis - 0.01, basis + 0.01
        if basis >= 0:
            a = max(0.0, a)
        if basis <= 0:
            b = min(0.0, b)
        lo[selected, 0] = max(lo[selected, 0], P[selected] * np.exp(a))
        hi[selected, 0] = min(hi[selected, 0], P[selected] * np.exp(b))
    high_ratio = lo.copy()
    low_ratio = hi.copy()
    high_ratio[selected] = hi[selected]
    low_ratio[selected] = lo[selected]
    rows = [
        high_ratio.T / hi[selected, :, None] - np.exp(-R[:, None] + 0.01),
        np.exp(-R[:, None] - 0.01) - low_ratio.T / lo[selected, :, None],
    ]
    if near is not None:
        if not np.isfinite(near) or near <= 0:
            raise ValueError("invalid entry quote")
        rows.append(np.stack([P - near - 1.0e-8, near - P - 1.0e-8]))
    if basis is not None:
        rows.append(np.full((1, len(P)), lo[selected, 0] - hi[selected, 0]))
    M = np.vstack(rows)
    if not np.isfinite(M).all():
        raise ValueError("non-finite restriction")
    return M


def certify(M):
    """Bracket the least maximum violation using a primal and dual simplex point."""
    A = np.asarray(M, dtype=float)
    if not np.isfinite(A).all() or A.ndim != 2 or not A.size:
        raise ValueError("invalid matrix")
    m, n = A.shape
    if np.max(A.min(axis=1)) > 1.0e-10:
        v = np.eye(m)[np.argmax(A.min(axis=1))]
        w = np.full(n, 1.0 / n)
    else:
        res = linprog(
            np.r_[np.zeros(n), 1.0],
            A_ub=np.column_stack((A, -np.ones(m))),
            b_ub=np.zeros(m),
            A_eq=np.r_[np.ones(n), 0.0][None, :],
            b_eq=[1.0],
            bounds=[(0, None)] * n + [(None, None)],
            method="highs-ds",
            options={
                "dual_feasibility_tolerance": 1.0e-10,
                "primal_feasibility_tolerance": 1.0e-10,
            },
        )
        if not res.success:
            raise ArithmeticError(res.message)
        v = np.maximum(-res.ineqlin.marginals, 0.0)
        w = np.maximum(res.x[:-1], 0.0)
        v /= v.sum()
        w /= w.sum()
    lower = float(np.min(v @ A))
    upper = float(np.max(A @ w))
    if not (lower <= upper + 1.0e-12 and np.isfinite([lower, upper]).all()):
        raise ArithmeticError("invalid separation bounds")
    return lower, upper, v, w
