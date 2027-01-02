"""One-date exchange audit. The next allocations cannot be used as a new D solution."""

import numpy as np


def audit_exchange(
    current,
    future,
    gamma,
    beta,
    old_price,
    old_debt,
    old_near,
    old_positions,
    exits,
    price,
    debt,
    quotes,
    positions,
    limit,
    floors,
    collateral_per_unit,
):
    """Return errors, updated consumption and shadow prices on equal-mass states.

    Ownership order is worker, producer, buyer, financier. Futures exclude
    the worker and only the buyer can borrow at its lower bound here.
    Quotes and exits are ordered by maturity. The original bond pays one.
    """
    c0, c1, g, b0, h0, payoff, b, f, h, floor = (
        np.asarray(x, dtype=float)
        for x in (
            current,
            future,
            gamma,
            old_debt,
            old_positions,
            exits,
            debt,
            quotes,
            positions,
            floors,
        )
    )
    scalars = np.array(
        [beta, old_price, old_near, price, limit, collateral_per_unit], dtype=float
    )
    if (
        scalars.shape != (6,)
        or not all(
            np.isfinite(x).all()
            for x in (c0, c1, g, b0, h0, payoff, b, f, h, floor, scalars)
        )
        or min(scalars[:-1]) <= 0
        or collateral_per_unit < 0
    ):
        raise ValueError("non-finite or invalid prices, margin, discount or limit")
    if (
        any(x.shape != (4,) for x in (c0, g, b0, b))
        or c1.ndim != 2
        or not len(c1)
        or c1.shape[1] != 4
        or payoff.shape != (len(c1), 2)
        or f.shape != (2,)
        or h.shape != (3, 2)
        or h0.shape != (3,)
        or floor.shape != (3,)
    ):
        raise ValueError("incorrect state or account dimensions")
    if min(g.min(), c0.min(), c1.min(), payoff.min(), f.min()) <= 0:
        raise ValueError("invalid primitives or submitted quote")
    if max(abs(b0.sum()), abs(h0.sum()), abs(h0).max() - limit) > 1e-10:
        raise ValueError("old allocation is not cleared")
    prior = np.outer(payoff[:, 0] - old_near, h0)
    trade = (payoff - f) @ h.T
    current_new = c0 + old_price * b0 - price * b
    future_new = c1 + b - b0
    future_new[:, 1:] += trade - prior
    if min(current_new.min(), future_new.min()) <= 0:
        raise ValueError("nonpositive consumption")
    gross = abs(h).sum(1)
    slack = min(
        (b[:3] - floor).min(),
        limit - gross.max(),
        price * b[-1] - collateral_per_unit * gross[-1],
    )
    multiplier = beta * (current_new / future_new) ** g
    euler = price - multiplier.mean(0)
    euler[2] = min(euler[2], b[2] - floor[2])
    state_prices = multiplier[:, 1:] / multiplier[:, 1:].sum(0)
    premium = state_prices.T @ (payoff - f)
    vertices = limit * np.vstack((np.eye(2), -np.eye(2)))
    gain = np.einsum("ijk,ik->ij", vertices[None, :, :] - h[:, None, :], premium).max(1)
    cash = max(
        abs(b.sum()),
        abs(h.sum(0)).max(),
        abs(trade.sum(1)).max(),
        abs(current_new.sum() - c0.sum()),
        abs(future_new.sum(1) - c1.sum(1)).max(),
    )
    return {
        "current": current_new,
        "future": future_new,
        "weights": multiplier,
        "ledger": float(cash),
        "bond": float(abs(euler).max()),
        "gross_slack": float(slack),
        "support": float(max(abs(gain).max(), abs(gain / limit).max())),
    }
