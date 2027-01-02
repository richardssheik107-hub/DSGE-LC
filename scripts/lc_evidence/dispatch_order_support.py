"""Conditional buyer-order tests, using D's lot fractions and technology.

These routines do not infer realized orders from factory inventories or solve
a new equilibrium. The state-price weights belong to the same downstream firm.
"""

import numpy as np

from .dispatch_linked_orders import FIRST, SECOND, A, _arrays

ADJUST = 0.15


def buyer_return(
    signed,
    previous,
    advance,
    next_order,
    next_value,
    next_point,
    next_advance,
    later_value,
    later_point,
):
    """Eliminate both queue shadows. All prices exclude the receiving fee.

    Returns today's marginal cost, next benefit and later benefit separately.
    For each successor add its conditional discounted later benefit, then
    discount the result once to the signing date. No physical probability
    belongs in these arrays.
    """
    c, x, r, c2, u, p, r2, v, p3 = _arrays(
        signed,
        previous,
        advance,
        next_order,
        next_value,
        next_point,
        next_advance,
        later_value,
        later_point,
    )
    if any((a < 0).any() for a in (c, x, c2, u, v)):
        raise ValueError("negative quantities or marginal products")
    return (
        ADJUST * (c - x) + 0.1875 * r / A,
        FIRST * u - 0.5625 * p - 0.0625 * r2 / A + ADJUST * (c2 - c) - 0.09375 * 0.02,
        SECOND * v - 0.1875 * p3,
    )


def use_floor(old_value, old_usage, new_usage):
    """Lower bound for optimal contract marginal product with separable receipts.

    Preserve downstream selling price, wage and the nondecreasing positive
    marginal cost schedule of flexible purchases. Labor and flexible inputs
    can adjust optimally. D's output elasticities are .6, .15 and .1.
    """
    u, x, y = _arrays(old_value, old_usage, new_usage)
    if any((a <= 0).any() for a in (u, x, y)):
        raise ValueError("positive interior inputs required")
    return u * (y / x) ** np.where(y <= x, -0.60, -0.75)


def continuation_floor(signed, old_usage, old_value, point_upper, mass_upper):
    """Lower support for k*C2 + discounted later marginal benefit.

    Each leaf may select its own C2>=0 here, only to relax the actual
    requirement of a single order before the next shock. Includes the
    possibility of zero discount mass. Return one floor per leaf; take
    the minimum over leaves at the same parent before the root comparison.
    """
    c, x, u, p, q = _arrays(signed, old_usage, old_value, point_upper, mass_upper)
    if (c < 0).any() or any((a <= 0).any() for a in (x, u, q)):
        raise ValueError("invalid current order, original use, value or mass bound")
    result = np.zeros_like(c)
    for alpha in (0.60, 0.75):
        # Let y=FIRST*C2 + SECOND*C. Minimize each power on y>=SECOND*C.
        y = np.maximum(
            SECOND * c,
            (alpha * q * SECOND * u * x**alpha * FIRST / ADJUST)
            ** (1.0 / (1.0 + alpha)),
        )
        v = ADJUST * (y - SECOND * c) / FIRST + q * (
            SECOND * u * (x / y) ** alpha - 0.1875 * p
        )
        result = np.minimum(result, v)
    return result


def joint_margin(
    benefit_floor, delivery, forward, target_upper, *, price_pad=0.0, multiplier=1.0
):
    """One-sided exclusion for a buyer who can reduce its long position.

    For normalized weights w, E_w[delivery-forward]>=-price_pad and
    E_w[benefit]<=target_upper are necessary. All values must refer to
    the same parent and identically ordered successors on the final axis.
    A positive minimum excludes that support; zero or negative is inconclusive.
    """
    g = np.asarray(benefit_floor, float)
    d = np.asarray(delivery, float)
    if g.ndim < 1 or not g.size or g.shape != d.shape:
        raise ValueError("aligned nonempty histories required")
    if not np.isfinite(g).all() or not np.isfinite(d).all():
        raise ValueError("nonfinite conditional inputs")
    f, t, p, m = [
        np.broadcast_to(v, g.shape[:-1])
        for v in _arrays(forward, target_upper, price_pad, multiplier)
    ]
    if (p < 0).any() or (m < 0).any():
        raise ValueError("nonnegative tolerance and multiplier required")
    return (g - m[..., None] * (d - f[..., None])).min(axis=-1) - t - m * p
