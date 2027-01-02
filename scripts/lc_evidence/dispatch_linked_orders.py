"""Conditional tests for D's production, contracts and flexible shipments.

Inputs are same-history observations or levels in the original model units.
No fitted parameters, original prices, survey data or solver states are stored.
"""

import numpy as np

A = 0.99
FIRST = 0.75 - 0.09375
SECOND = 0.25 + A * 0.09375
ETA = SECOND / FIRST


def _arrays(*args):
    rows = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in args))
    if any(v.size == 0 or not np.isfinite(v).all() for v in rows):
        raise ValueError("finite nonempty inputs required")
    return rows


def next_pickup(previous_title, title, pickup):
    """Next X from seller-site client title W + R/2, excluding buyer stocks.

    Signed output is intentional. A negative prediction rejects nonnegative
    lots, and must not be replaced by zero.
    """
    old, current, x = _arrays(previous_title, title, pickup)
    if any((a < 0).any() for a in (old, current, x)):
        raise ValueError("expected nonnegative levels")
    return 6.93 * current + 3.6201 * old - (397 / 300) * x


def horizon_gap(distance, entry, exit):
    """Optimistic residual distance, preserving a common path across items.

    distance is the distance of the initial forecast to each admissible
    interval. entry/exit are log levels, shape (3, paths, items). The middle
    row can be a diagnostic. There is no equilibrium score for that row.
    """
    a, z, d = (np.asarray(v, float) for v in (entry, exit, distance))
    if (
        a.shape != z.shape
        or d.ndim != 2
        or a.shape != (3, *d.shape)
        or d.size == 0
        or (d < 0).any()
        or any(not np.isfinite(v).all() for v in (a, z, d))
    ):
        raise ValueError("unpaired log levels or invalid distances")
    da, dz = np.diff(a, axis=0), np.diff(z, axis=0)
    net = np.abs((dz - da).sum(axis=0))
    legs = np.abs(dz - da).sum(axis=0)
    gross = (np.abs(dz) + np.abs(da)).sum(axis=0)
    return np.maximum(0.0, d - np.stack([net, legs, gross])).max(axis=2)


def joint_use_limits(
    stock,
    q_low,
    s_low,
    s_high,
    v_low,
    j_high,
    old_pickup,
    old_next_gate,
    change_cap=0.0,
):
    """Favorable x floor and f ceiling under a bound on df' + FIRST*dC.

    stock is the initial plant level. q_low and s_low/s_high are current
    levels, v_low and j_high are gross next/current quantity and stock ratios.
    old_pickup, old_next_gate and change_cap are levels. No price change
    or later admissibility is inferred. The two extrema may not coexist.
    """
    r, q, lo, hi, v, j, x0, g0, cap = _arrays(
        stock,
        q_low,
        s_low,
        s_high,
        v_low,
        j_high,
        old_pickup,
        old_next_gate,
        change_cap,
    )
    if (
        any((a <= 0).any() for a in (r, q, lo, v, j, x0, g0))
        or (lo > hi).any()
        or (v <= ETA).any()
        or (j >= A + ETA).any()
    ):
        raise ValueError("invalid quantities or no lower-endpoint bound")

    def required(s):
        return x0 + (q * v + (A - j) * s - g0 - cap) / ETA

    return np.minimum(required(lo), required(hi)), q + A * r - lo - required(lo)


def minimum_spot(
    d, x, production_high, omega, a0, technology, fee, threshold, other_cost=0.0
):
    """Lower bound on spot from worker consumption with current inputs d,x.

    d is an upper bound on flexible use and receipt, x a strictly positive
    lower bound on contract use. No carry or redirection. Use model units
    before evaluating the marginal receiving fee. other_cost is a lower
    bound on other resource costs, with any budget tolerance already deducted.
    """
    d, x, q, o, a0, tech, fee, star, cost = _arrays(
        d, x, production_high, omega, a0, technology, fee, threshold, other_cost
    )
    if (
        any((a <= 0).any() for a in (d, x, q, o, a0, tech))
        or (o >= 1).any()
        or (fee < 0).any()
        or (star < 0).any()
    ):
        raise ValueError("requires interior inputs and nonnegative fee")
    c = a0 * (1 - o) ** 2
    coef = tech * o**2 * (0.6 / c) ** 0.6 * d**0.15 * x**0.1

    def revenue(t):
        return (coef * (1 - t) ** 1.2 / t**2) ** 2.5

    # As the revenue share t rises, revenue and final output fall while
    # wages and worker consumption rise. The high endpoint gives a lower price.
    lo, hi = np.zeros_like(c), np.ones_like(c)
    for _ in range(54):
        t = (lo + hi) / 2
        w = c / (1 - t) ** 2
        final = revenue(t) / t
        worker = w**2 / (final * (1 - 0.4 * t) + w * q / 5)
        feasible = final >= worker + cost
        lo = np.where(feasible, t, lo)
        hi = np.where(feasible, hi, t)
    if (lo <= 0).any() or (hi >= 1).any():
        raise ValueError("unresolved interior bound")
    return 0.15 * revenue(hi) / d - fee * np.maximum(d - star, 0)


def signed_changes(gate_change, flexible_change):
    """Invert D's two-lot X along the last axis. Earlier orders are unchanged.

    Signed differences of contemporaneous flows relative to one reference
    path. Returns differences in orders signed one month before each pickup.
    No feasibility, common information or willingness to trade is implied.
    """
    dg, df = _arrays(gate_change, flexible_change)
    if dg.ndim == 0:
        raise ValueError("chronological axis missing")
    out = np.empty_like(dg)
    previous = 0.0
    for t in range(dg.shape[-1]):
        out[..., t] = (dg[..., t] - df[..., t] - SECOND * previous) / FIRST
        previous = out[..., t]
    return out


def shifted_lot(amount):
    """Shift a single new order by one month. Four dates starting at signing.

    Return the changes in pickup, paid amounts not collected, preproduction
    and total contract production incl. both own and toll amounts.
    """
    (d,) = _arrays(amount)
    if (d < 0).any():
        raise ValueError("shift must be nonnegative")
    dc = d[..., None] * np.array([-1.0, 1.0, 0.0, 0.0])
    lag = np.roll(dc, 1, axis=-1)
    due = 0.75 * lag + 0.25 * np.roll(lag, 1, axis=-1)
    paid = 0.09375 * lag
    reserve = 0.25 * (0.75 * dc + 0.25 * lag) / A
    pickup = due - paid + A * np.roll(paid, 1, axis=-1)
    return pickup, paid, reserve, 0.75 * due + reserve
