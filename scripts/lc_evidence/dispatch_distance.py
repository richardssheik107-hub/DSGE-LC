"""Certified L-infinity distance from a target to a shared-weight branch hull."""

from fractions import Fraction
from math import fsum, inf, isfinite, nextafter
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog


def _integer_ratios(values):
    """Express binary64 values as integers over a shared power-of-two denominator."""
    ratios = [value.as_integer_ratio() for value in values]
    denominator = max(q for _, q in ratios)
    return [p * (denominator // q) for p, q in ratios], denominator


def _rounded(value, outward):
    rounded = float(value)
    if (Fraction(rounded) - value) * outward < 0:
        return nextafter(rounded, outward * inf)
    return rounded


def _direction(values):
    integers, denominator = _integer_ratios(values.tolist())
    total = max(denominator, sum(abs(p) for p in integers))
    return [(-1 if p < 0 else 1) * _rounded(Fraction(abs(p), total), -1) for p in integers]


def _solve(residuals):
    n, d = residuals.shape
    inequalities = np.column_stack((np.concatenate((residuals.T, -residuals.T), axis=0),
                                    -np.ones(2 * d)))
    options = dict(parallel=False, primal_feasibility_tolerance=1e-10,
                   dual_feasibility_tolerance=1e-10)
    problem = dict(c=np.r_[np.zeros(n), 1.0], A_ub=inequalities, b_ub=np.zeros(2 * d),
                   A_eq=np.r_[np.ones(n), 0.0][None, :], b_eq=[1.0], bounds=(0, None),
                   method="highs-ds")
    with warnings.catch_warnings():
        # SciPy forwards these two native HiGHS options verbatim.
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*",
                                category=OptimizeWarning)
        result = linprog(**problem, options=dict(options, threads=1))
        if not result.success and result.status == 4:
            # A preinitialized HiGHS scheduler can reject a new thread count.
            # Keep the serial simplex algorithm without resetting global state.
            result = linprog(**problem, options=options)
    if not result.success or result.x is None or result.x.shape != (n + 1,):
        raise RuntimeError("convex hull distance: no LP weight witness")
    weights = result.x[:n]
    if not np.isfinite(weights).all():
        raise RuntimeError("convex hull distance: nonfinite weight witness")
    weights = np.maximum(weights, 0.0)
    total = fsum(weights)
    if not isfinite(total) or total <= 0:
        raise RuntimeError("convex hull distance: empty weight witness after clipping")
    marginals = np.asarray(result.ineqlin.marginals)
    if marginals.shape != (2 * d,) or not np.isfinite(marginals).all():
        raise RuntimeError("convex hull distance: no finite separation witness")
    return weights / total, _direction(marginals[:d] - marginals[d:])


def distance(points, target):
    """Bracket the minimum max absolute difference in original log units.

    ``weights`` is in input row order. Divide these nonnegative numbers by
    their exact sum to reproduce the simplex witness. ``point`` is the rounded
    corresponding mixture. ``nearest`` is the rounded residual infinity norm
    of that mixture, ``upper`` rounds it up, and ``norm`` is the target infinity
    norm. For the lower bound, ``direction`` has L1 norm at most one. Evaluate
    max(0, direction @ target - max(points @ direction)), rounding down.
    A positive lower bound excludes membership. A zero upper bound certifies
    membership. For a tolerance test, compare both bounds with the tolerance.
    Bounds concern binary64 inputs and can retain a numerical gap.
    """
    x, y = np.asarray(points), np.asarray(target)
    if np.iscomplexobj(x) or np.iscomplexobj(y):
        raise ValueError("convex hull distance requires real inputs")
    x, y = x.astype(np.float64, copy=False), y.astype(np.float64, copy=False)
    if (x.ndim != 2 or not x.shape[0] or not 1 <= x.shape[1] <= 4 or
            y.shape != (x.shape[1],) or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("expected nonempty finite N x d points and d-vector target, 1 <= d <= 4")

    unique, indices = np.unique(x, axis=0, return_index=True)
    d = x.shape[1]
    inputs, denominator = _integer_ratios(np.r_[unique.ravel(), y].tolist())
    y_int = inputs[-d:]
    rows = [inputs[i:i + d] for i in range(0, len(inputs) - d, d)]
    if len(rows) == 1:
        weights = np.ones(1)
        residual = [b - a for a, b in zip(rows[0], y_int)]
        j = max(range(d), key=lambda k: abs(residual[k]))
        direction = [0.0] * d
        direction[j] = float(int(residual[j] > 0) - int(residual[j] < 0))
    else:
        with np.errstate(over="ignore"):
            centered = unique - y
        if not np.isfinite(centered).all():
            centered = unique / 2 - y / 2
        weights, direction = _solve(centered / np.max(np.abs(centered)))

    weight_int, _ = _integer_ratios(weights.tolist())
    weight_sum = sum(weight_int)
    active = [(w, row) for w, row in zip(weight_int, rows) if w]
    if weight_sum <= 0 or any(w < 0 for w, _ in active):
        raise RuntimeError("convex hull distance: weights do not certify simplex feasibility")
    mixture = [sum(w * row[j] for w, row in active) for j in range(d)]
    error = max(abs(m - t * weight_sum) for m, t in zip(mixture, y_int))
    exact_upper = Fraction(error, denominator * weight_sum)

    direction_int, direction_denominator = _integer_ratios(direction)
    if sum(abs(v) for v in direction_int) > direction_denominator:
        raise RuntimeError("convex hull distance: separating direction exceeds unit L1 norm")
    support = max(sum(v * z for v, z in zip(direction_int, row)) for row in rows)
    signed = sum(v * z for v, z in zip(direction_int, y_int)) - support
    exact_lower = Fraction(max(0, signed), denominator * direction_denominator)
    if exact_lower > exact_upper:
        raise RuntimeError("convex hull distance: incompatible distance certificates")
    try:
        lower, upper = _rounded(exact_lower, -1), _rounded(exact_upper, 1)
    except OverflowError as exc:
        raise RuntimeError("convex hull distance exceeds finite float range") from exc
    if not isfinite(upper):
        raise RuntimeError("convex hull distance exceeds finite float range")
    lifted = np.zeros(x.shape[0])
    lifted[indices] = weights
    return dict(lower=lower, upper=upper, nearest=float(exact_upper), norm=float(np.max(np.abs(y))),
                weights=lifted.tolist(), direction=direction,
                point=[float(Fraction(m, denominator * weight_sum)) for m in mixture])
