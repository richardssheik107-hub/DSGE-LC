"""D two-month material and pricing diagnostics. No data, fitting or policy changes."""

import numpy as np

from .dispatch_linked_orders import ETA, FIRST, SECOND, A, _arrays, minimum_spot


def ledger(stock, q, s, q_next, s_next, older, previous, current):
    """Original orders, then gate, contract and flexible deliveries on two dates.

    Inputs are levels in common units. Negative free shipments signal a
    violation, not a reason to clip or drop the observation.
    """
    values = _arrays(stock, q, s, q_next, s_next, older, previous, current)
    if any((x < 0).any() for x in values):
        raise ValueError("expected nonnegative quantities")
    old, q, s, q_next, s_next, older, previous, current = values
    gate = np.stack((q + A * old - s, q_next + A * s - s_next), axis=-1)
    pickup = np.stack(
        (FIRST * previous + SECOND * older, FIRST * current + SECOND * previous),
        axis=-1,
    )
    return gate, pickup, gate - pickup


def order_screen(
    stock,
    q_max,
    s_min,
    v_min,
    j_max,
    gate_next_old,
    order_change,
    pickup_old,
    change_cap=0.0,
):
    """Optimistic current f given a proposed change in previous orders.

    v,j are next/current output and stock ratios. Assumes unchanged older
    orders and an upper limit on the change of next f plus FIRST times
    the change of current orders. Returned production is evaluated only
    at s_min. It need not be a global production ceiling or attainable.
    """
    old, q, s, v, j, g, dc, x, cap = _arrays(
        stock,
        q_max,
        s_min,
        v_min,
        j_max,
        gate_next_old,
        order_change,
        pickup_old,
        change_cap,
    )
    if (
        any((x0 < 0).any() for x0 in (old, q, s, g, x))
        or (j <= 0).any()
        or (v <= ETA).any()
        or (j >= v + A).any()
    ):
        raise ValueError("invalid levels or no monotone bound")
    q_at_s = np.minimum(q, (g + SECOND * dc + cap + (j - A) * s) / v)
    pickup = x + FIRST * dc
    return q_at_s, pickup, q_at_s + A * old - s - pickup


def offer_floor(
    flex,
    pickup,
    production_high,
    omega,
    a0,
    technology,
    fee,
    threshold,
    costs,
    parent_nonworkers,
    parent_price,
    tol=1e-8,
):
    """Additional E35 necessary restriction for one of 16 joint innovations.

    Parent nonworker total and bond price are held, not re-estimated.
    Production and costs may be conservative bounds. Returning lower
    offers does not establish an equilibrium or admissibility.
    """
    y, price, margin = _arrays(parent_nonworkers, parent_price, tol)
    if (y < 0).any() or (price <= 0).any() or (margin < 0).any():
        raise ValueError("invalid inherited resources or tolerance")
    minimum = y * np.sqrt(0.99 / (16 * (price + margin)))
    return minimum_spot(
        flex,
        pickup,
        production_high,
        omega,
        a0,
        technology,
        fee,
        threshold,
        np.asarray(costs, float) + minimum - 2 * margin,
    )


def related_balances(order_change):
    """Change in client title, free stock and next pickup at fixed plant total.

    Only this new order moves. Paid-but-uncollected title at signing is
    inherited. Half the new reserve belongs to the client.
    """
    (change,) = _arrays(order_change)
    reserve = 0.25 * 0.75 * change / A
    return 0.5 * reserve, -reserve, FIRST * change


def extra_invoice(spot, reference, quantity):
    """Incremental cash for uniform repricing, producer first.

    No intermediation, fees or timing difference. A marginal offer alone
    cannot identify the payment on the whole quantity.
    """
    s, b, q = _arrays(spot, reference, quantity)
    if (s <= 0).any() or (b <= 0).any() or (q < 0).any():
        raise ValueError("nonpositive price or negative quantity")
    amount = (b - s) * q
    return amount, -amount
