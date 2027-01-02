"""Seller-side necessary conditions for D. No equilibrium is estimated here.

All inputs are levels in matching model units. The traded claim pays next
spot. The seller can reduce a short, today's free stock is positive, and
the producer values storage, the bond and the claim with one pricing kernel.
"""

from itertools import combinations

import numpy as np

from .dispatch_linked_orders import A, _arrays

SHARE = 0.25


def required_value(
    burden, stock, adjustment, bond, forward, *, equation_pad=0.0, price_pad=0.0
):
    """Lower bound on the weighted mean of the composite next value.

    A positive current burden is needed when only an upper bound on the
    discount mass is available. Both pads loosen, never tighten, the test.
    """
    l, i, k, q, f, e, p = _arrays(
        burden, stock, adjustment, bond, forward, equation_pad, price_pad
    )
    if (
        any((x <= 0).any() for x in (l - e, i, k, q, f))
        or (e < 0).any()
        or (p < 0).any()
    ):
        raise ValueError(
            "positive interior burden, stock, adjustment, bond and price required"
        )
    return (l - e) / (q + e) + k * i - A * (f + p)


def composite(free, urgency, receipt_difference, adjustment):
    """The increment in revenue belongs to the seller. It is not a buyer fee."""
    i, u, delta, k = _arrays(free, urgency, receipt_difference, adjustment)
    if (i < 0).any() or (u < 0).any() or (k <= 0).any():
        raise ValueError("invalid successor levels")
    return k * i + A * ((1 - SHARE) * u + delta)


def physical_floor(
    required, available, trigger, adjustment, service, *, receipt_cap=0.0
):
    """Minimum free stock in at least one branch under the lot balance.

    available is an upper bound for f'+I'. trigger = A*I/share - .75*L'.
    U'=service*share*(f'-trigger)_+. A single upper bound on the marginal
    revenue difference must cover every branch to which it is applied.
    Infinity means not even all stock suffices. A finite floor is necessary
    only; capacity and zero-order endpoints are closed relaxations.
    """
    g, b, v, k, u, p = _arrays(
        required, available, trigger, adjustment, service, receipt_cap
    )
    c = A * (1 - SHARE) * SHARE * u
    if (b < 0).any() or (u < 0).any() or (k <= c).any():
        raise ValueError("require available >= 0 and adjustment > service slope >= 0")
    t = g - A * p
    # Invert the maximum of two increasing lines on [0,b].
    floor = np.maximum(0.0, np.minimum(t / k, (t - c * (b - v)) / (k - c)))
    return np.where(t > k * b + c * np.maximum(-v, 0.0), np.inf, floor)


def planned_floor(
    burden,
    stock,
    adjustment,
    bond,
    forward,
    service,
    plan,
    due,
    reserve_min,
    *,
    equation_pad=0.0,
    price_pad=0.0,
    mean_receipt_cap=0.0,
):
    """Lower bound on mean I' with the plan equation, not on every I'.

    Assumes A*I >= share*.75*L' and the original nonnegative flexible
    receipts. The same normalized seller weights must be used for all terms.
    """
    l, i, k, q, f, u, h, x, r, e, p, delta = _arrays(
        burden,
        stock,
        adjustment,
        bond,
        forward,
        service,
        plan,
        due,
        reserve_min,
        equation_pad,
        price_pad,
        mean_receipt_cap,
    )
    c = A * (1 - SHARE) * SHARE * u
    if (
        (k <= c).any()
        or (A * i < SHARE * 0.75 * x).any()
        or any((a < 0).any() for a in (x, u, h, r))
    ):
        raise ValueError(
            "plan bound requires a nonnegative dispatch trigger and valid slopes"
        )
    # Subtract the plan error in unnormalized units before dividing by q+e.
    g = required_value(l - c * e, i, k, q, f, equation_pad=e, price_pad=p)
    return np.maximum(0.0, (g - c * (h + A * i - 0.75 * x - r) - A * delta) / (k - c))


def maximum_at_plan(outputs, values, plan, tolerance=0.0):
    """Maximize a value on a finite joint support with one mean restriction.

    The final axis indexes matched branches. Return -inf if the mean is
    impossible. An extreme measure uses at most two atoms, including when
    the two sides of the plan tolerance coincide.
    """
    x, y = np.asarray(outputs, float), np.asarray(values, float)
    if (
        x.ndim < 1
        or not x.size
        or x.shape != y.shape
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("aligned finite branch values required")
    h, t = [np.broadcast_to(a, x.shape[:-1]) for a in _arrays(plan, tolerance)]
    if (t < 0).any():
        raise ValueError("negative tolerance")
    l, r = h - t, h + t
    best = np.max(
        np.where((x >= l[..., None]) & (x <= r[..., None]), y, -np.inf), axis=-1
    )
    for i, j in combinations(range(x.shape[-1]), 2):
        a, b = x[..., i], x[..., j]
        for z in (l, r):
            ok = (np.minimum(a, b) <= z) & (z <= np.maximum(a, b)) & (a != b)
            w = np.divide(z - a, b - a, out=np.zeros_like(h), where=ok)
            best = np.maximum(
                best, np.where(ok, (1 - w) * y[..., i] + w * y[..., j], -np.inf)
            )
    return best
