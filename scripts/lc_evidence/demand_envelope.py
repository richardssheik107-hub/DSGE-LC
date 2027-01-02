"""Distance to an admissible demand intercept under a frozen linear moment map."""

from itertools import combinations

import numpy as np
from scipy.optimize import linprog


def radius_problem(moments, sample, threat, intercept, width=1.0e-7):
    """Find the least standardized moment radius compatible with an intercept bound.

    Each row of moments is the contribution of an independent unit of variance
    in shock units. The target uses variances for scaling the diagonal and
    their geometric mean for the off-diagonal term. This is a numerical bracket
    for the closed inequality, not confirmation of a positive equilibrium.
    """
    model, target, h = (np.asarray(a, dtype=float) for a in (moments, sample, threat))
    if (
        model.shape != (4, 2, 2)
        or target.shape != (2, 2)
        or h.shape != (4,)
        or not all(np.isfinite(v).all() for v in (model, target, h, intercept))
        or min(target.diagonal()) <= 0
        or np.min(model[:, 0, 0]) <= 0
        or np.min(h) < 0
        or intercept <= 0
        or not 1.0e-10 <= width <= 0.01
    ):
        raise ValueError("invalid moment envelope")
    if not np.allclose(
        model, model.transpose(0, 2, 1), atol=1.0e-12, rtol=1.0e-11
    ) or not np.allclose(target, target.T, atol=1.0e-12, rtol=1.0e-11):
        raise ValueError("asymmetric covariance")
    if (
        np.min(np.linalg.eigvalsh(target)) < -1.0e-12
        or np.min(np.linalg.eigvalsh(model)) < -1.0e-12
    ):
        raise ValueError("indefinite covariance")
    scale = np.sqrt(np.outer(target.diagonal(), target.diagonal()))
    i, j = np.triu_indices(2)
    coeff = (model / scale)[:, i, j].T
    desired = (target / scale)[i, j]
    # Normalize columns by their largest coefficient for vertex enumeration.
    norm = coeff.max(axis=0)
    A = coeff / norm
    G = np.vstack((A, -A, -np.eye(4)))
    b = np.r_[desired, -desired, np.zeros(4)]
    vec = np.r_[np.ones(6), np.zeros(4)]
    lp = linprog(
        np.r_[np.zeros(4), 1.0],
        A_ub=np.c_[G, -vec],
        b_ub=b,
        bounds=(0, None),
        method="highs",
        options={
            "primal_feasibility_tolerance": 1.0e-10,
            "dual_feasibility_tolerance": 1.0e-10,
        },
    )
    if not lp.success:
        raise ArithmeticError(lp.message)
    select = np.array(list(combinations(range(len(G)), 4)))
    mat = G[select]
    sv = np.linalg.svd(mat, compute_uv=False)
    good = sv[:, -1] > 1.0e-12 * sv[:, 0]
    if np.any((~good) & (sv[:, -1] > 1.0e-14 * sv[:, 0])):
        raise ArithmeticError("ambiguous active sets")
    keys = select[good]
    pairs = np.linalg.solve(mat[good], np.c_[b, vec][keys])
    shift, slope = pairs[:, :, 0], pairs[:, :, 1]

    def inspect(rad):
        # Every extremum of the linear constraints is on an enumerated face.
        # Taking the minimum of a concave loss over these vertices is exact.
        Z = shift + rad * slope
        peak = (Z @ G.T - (b + rad * vec)).max(1)
        ok = np.flatnonzero(peak <= 2.0e-10)
        if not len(ok):
            return np.inf, None
        variance = np.maximum(Z[ok], 0) / norm
        loss = np.sqrt(variance) @ h
        k = np.argmin(loss)
        return float(loss[k]), variance[k]

    low = 0.0
    high = 1.0
    if inspect(low)[0] <= intercept:
        high = 0.0
    while high - low > width:
        mid = (high + low) * 0.5
        if inspect(mid)[0] <= intercept:
            high = mid
        else:
            low = mid
    loss, v = inspect(high)
    lower_loss, _ = inspect(low)
    if (
        v is None
        or loss > intercept + 1.0e-10
        or np.max(abs(coeff @ v - desired)) > high + 1.0e-9
        or high < lp.fun - 1.0e-8
        or (high > 0 and lower_loss <= intercept)
    ):
        raise ArithmeticError("inconsistent bracket")
    return {
        "unrestricted": float(lp.fun),
        "lower": low,
        "upper": high,
        "variance": v,
        "residual": coeff @ v - desired,
        "intercept_remaining": intercept - loss,
        "loss_below": lower_loss if np.isfinite(lower_loss) else None,
        "faces": int(good.sum()),
    }
