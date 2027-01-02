"""Outer tests of two stock equations using common-unit spot and stock ratios."""

from itertools import product

import numpy as np
from scipy.optimize import linprog


def band(y, width, direction=True):
    left, right = y - width, y + width
    if direction:
        if y > 0:
            left = max(left, 0.0)
        elif y < 0:
            right = min(right, 0.0)
        else:
            left = right = 0.0
    return np.array([left, right])


def stock_pair(
    alpha, lo, hi, c0, dp, ds, b0, b1, P, S, width=0.01, eps=1.1e-8, fixed_entry=False
):
    """Vector is p0,p1,s0,s1. All uncertainty is widened in favour of feasibility."""
    if not (
        0 < alpha <= 1 and 0 < lo <= hi and c0 > 0 and 0 <= eps < c0 and width >= 0
    ):
        raise ValueError("parameter bounds")
    if not np.isfinite([alpha, lo, hi, c0, dp, ds, b0, b1, width, eps, *P, *S]).all():
        raise ValueError("finite data required")
    if not (0 <= P[0] < P[1] and 0 <= S[0] < S[1]):
        raise ValueError("support bounds")
    b = alpha * np.exp(band(b0, 0 if fixed_entry else width)) - 1
    v = alpha * np.exp(band(b1, width)) - 1
    ap = np.exp(band(dp, width))
    si = np.exp(band(ds, width))
    mat = [
        [-ap[1], 1, 0, 0],
        [ap[0], -1, 0, 0],
        [0, 0, -si[1], 1],
        [0, 0, si[0], -1],
        [-b[1], 0, lo, 0],
        [b[0], 0, -hi, 0],
        [0, -v[1], 0, lo],
        [0, v[0], 0, -hi],
    ]
    rhs = [0.0, 0.0, 0.0, 0.0, c0 + eps, -c0 + eps, c0 + eps, -c0 + eps]
    # If both measured stocks are positive, a positive common price
    # intercept cancels. A direction reversal requires a change in slope.
    dif = [u * r - t for u, r, t in product(v, ap, b)]
    wrong = (si[0] > 1 and max(dif) <= 0) or (si[1] < 1 and min(dif) >= 0)
    need = abs(np.log(si[0] if ds > 0 else si[1])) if wrong else 0.0
    return (
        np.asarray(mat),
        np.asarray(rhs),
        [P, P, S, S],
        (min(dif), max(dif), float(need)),
    )


def check_pair(*args, **kwargs):
    A, b, box, delta = stock_pair(*args, **kwargs)
    res = linprog(
        np.zeros(4),
        A_ub=A,
        b_ub=b,
        bounds=box,
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
        },
    )
    if res.status == 0:
        if np.max(A @ res.x - b) > 2e-9 or any(
            x < lo - 2e-9 or x > hi + 2e-9 for x, (lo, hi) in zip(res.x, box)
        ):
            raise ArithmeticError("primal residual")
        return {"outer": True, "delta": delta, "witness": res.x.tolist()}
    if res.status != 2:
        raise ArithmeticError(res.message)
    # Compute a nonnegative combination of inequalities. A nonzero
    # coefficient sum on the unknown levels is conservatively bounded over
    # the original box, never treated as zero by tolerance.
    mat = np.vstack([A, np.eye(4), -np.eye(4)])
    rhs = np.r_[b, np.array(box)[:, 1], -np.array(box)[:, 0]]
    cert = linprog(
        rhs,
        A_eq=np.vstack((mat.T, np.ones(len(rhs)))),
        b_eq=[0, 0, 0, 0, 1],
        bounds=(0, None),
        method="highs",
    )
    if not cert.success:
        raise ArithmeticError(cert.message)
    y = np.maximum(cert.x, 0)
    margin = (
        np.minimum(
            (y @ mat) * np.array(box)[:, 0], (y @ mat) * np.array(box)[:, 1]
        ).sum()
        - y @ rhs
    )
    if margin < 1e-10:
        raise ArithmeticError("unproved")
    return {
        "outer": False,
        "delta": delta,
        "multiplier": y.tolist(),
        "margin": float(margin),
    }
