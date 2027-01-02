"""Separate centered forecast dispersion from location. Audit local corner effects.

No historical panels are embedded. A linearized release is not a feasible
replacement policy. Its derivatives only concern the numerical continuation.
"""

import numpy as np
from scipy.spatial.distance import cdist


def energy_parts(reference, other, observed):
    """Equal masses within each ensemble. Negative changes improve the score.

    Return the two scores, mean effect, centered-law effect and point loss
    change. The mean and shape split averages both possible replacement orders.
    The point loss uses Euclidean distance, not the energy of a distribution.
    """
    a, b, y = [np.asarray(x, float) for x in (reference, other, observed)]
    if (
        y.ndim != 1
        or y.size == 0
        or not np.isfinite(y).all()
        or any(
            x.ndim != 2
            or x.shape[1:] != y.shape
            or x.size == 0
            or not np.isfinite(x).all()
            for x in (a, b)
        )
    ):
        raise ValueError("nonempty finite ensembles and matching observation required")
    x0, x1 = a.mean(0), b.mean(0)
    shift = x1 - x0

    def scores(x, delta):
        spread = 0.5 * cdist(x, x).mean()
        return (
            np.linalg.norm(x - y, axis=1).mean() - spread,
            np.linalg.norm(x + delta - y, axis=1).mean() - spread,
        )

    aa, ab = scores(a, shift)
    bb, ba = scores(b, -shift)
    return np.array(
        [
            aa,
            bb,
            0.5 * ((ab - aa) + (bb - ba)),
            0.5 * ((ba - aa) + (bb - ab)),
            np.linalg.norm(x1 - y) - np.linalg.norm(x0 - y),
        ]
    )


def local_release(jacobian, gradient, price_derivative, k):
    """Linearized constrained minus interior displacement, including plan feedback.

    Axes are (..., branch, condition, control). Conditions are use and stock,
    controls are production and inventory. Both equations contain -k times
    the shared plan. Price has the same direct derivative. No clipping.
    """
    j, g, d = [np.asarray(x, float) for x in (jacobian, gradient, price_derivative)]
    if (
        j.ndim < 3
        or j.shape[-2:] != (2, 2)
        or not j.size
        or g.shape != j.shape[:-1]
        or d.shape != g.shape
        or not np.isfinite(k)
        or k < 0
        or not all(np.isfinite(x).all() for x in (j, g, d))
    ):
        raise ValueError("incompatible sizes or invalid inputs")
    # Two right-hand sides: fixed-plan displacement and response to the common plan.
    r = np.linalg.solve(j, np.stack((g, np.full_like(g, k)), axis=-1))
    feedback = 1 - r[..., 0, 1].mean(-1)
    if np.min(feedback) <= 1.0e-12 or not np.isfinite(feedback).all():
        raise ArithmeticError("nonpositive or unresolved plan denominator")
    dh = r[..., 0, 0].mean(-1) / feedback
    movement = r[..., 0] + r[..., 1] * dh[..., None, None]
    price = np.sum(d * movement, axis=-1) - k * dh[..., None]
    return dh, price.mean(-1), movement, feedback
