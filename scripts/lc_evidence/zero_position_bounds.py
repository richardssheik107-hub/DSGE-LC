"""Necessary quote intervals for zero additional futures holdings under a common gross limit.

The existing near quote and allocation stay fixed. Check absolute and per-unit
first-order gains using each owner's normalized, probability-inclusive state
prices. This does not solve a market with endogenous longer-dated positions.
"""

import numpy as np


def _finite(*args):
    values = tuple(np.asarray(item, dtype=float) for item in args)
    if not all(np.isfinite(item).all() for item in values):
        raise ValueError("nonfinite input")
    return values


def quote_box(gap, positions, limit, second, tolerance=1e-8):
    """Rows index addresses, columns index owners. 'second' is each owner's value."""
    d, h, cap, v, tol = _finite(gap, positions, limit, second, tolerance)
    if (
        d.ndim != 2
        or not d.size
        or h.shape != d.shape
        or v.shape != d.shape
        or cap.ndim
        or cap <= 0
        or tol.ndim
        or tol < 0
        or np.any(v <= 0)
        or np.max(abs(h)) > cap + 1e-12
        or np.max(abs(h.sum(1))) > 1e-10
    ):
        raise ValueError("invalid valuation, gross limit, clearance, or shape")
    radius = d * h / cap + min(tol, tol / cap)
    if np.any(np.abs(d) > radius):
        raise ValueError("near holding itself violates the vertex test")
    lo = np.max(v - radius, axis=1)
    hi = np.min(v + radius, axis=1)
    return radius, np.maximum(0.0, lo), hi


def joint_exit(weights, radii, lower, upper):
    """Test a common third price for an admissible set of next second prices.

    Returns masks for empty successor boxes, sufficient midpoint witnesses,
    and rigorous-in-real-arithmetic pair exclusions. Unresolved boxes are
    neither accepted nor rejected. A third price is local to its opening.
    """
    w, r, lo, hi = _finite(weights, radii, lower, upper)
    if (
        w.ndim != 3
        or not w.size
        or r.shape != w.shape[:2]
        or lo.shape != w.shape[::2]
        or hi.shape != lo.shape
        or np.any(w <= 0)
        or np.any(r < 0)
        or np.any(lo < 0)
        or np.any(hi <= 0)
        or np.max(abs(w.sum(-1) - 1)) > 1e-12
    ):
        raise ValueError("check the addresses, radii and state-price normalization")
    empty = (lo > hi).any(1)
    center = 0.5 * (lo + hi)
    values = np.einsum("ijk,ik->ij", w, center)
    left = np.maximum(0.0, (values - r).max(1))
    right = (values + r).min(1)
    witness = (~empty) & (left <= right)
    # For the same H' vector in BOTH valuations, distinguish opposite owners.
    # min_{lo <= x <= hi} (w_i-w_j) x - r_i - r_j.
    diff = w[:, :, None, :] - w[:, None, :, :]
    worst = np.einsum("nijk,nk->nij", diff, center) - np.einsum(
        "nijk,nk->nij", abs(diff), 0.5 * (hi - lo)
    )
    separation = (worst - r[:, :, None] - r[:, None, :]).max((1, 2))
    # Leave roundoff-sized separations undecided.
    guard = 1e-12 * np.maximum(1.0, hi.max(1))
    reject = (~empty) & (separation > guard)
    if np.any(reject & witness):
        raise ArithmeticError("inconsistent midpoint and certificate")
    return {
        "empty": empty,
        "witness": witness,
        "reject": reject,
        "unresolved": ~(empty | witness | reject),
        "separation": separation,
        "second": center,
        "third": 0.5 * (left + right),
    }
