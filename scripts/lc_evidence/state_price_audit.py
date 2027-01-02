"""Recover two linked revisions from a positive full tree of horizon-four pricing masses."""

import numpy as np


def path_quotes(spot, probability, history):
    """Mark the three consecutive maturities without resetting the middle quote.

    spot contains five level vectors, each in contiguous child order.
    probability is a normalized state-price measure on leaves, not an
    empirical frequency. A time-consistent kernel is induced by conditioning.
    """
    if len(spot) != 5 or len(history) != 2:
        raise ValueError("four forward levels and two realized branches required")
    x = [np.asarray(v, float) for v in spot]
    w = np.asarray(probability, float)
    if x[1].ndim != 1:
        raise ValueError("expected one price per state")
    n = x[1].size
    if n < 2 or any(v.shape != (n**j,) for j, v in enumerate(x)) or w.shape != (n**4,):
        raise ValueError("tree dimensions")
    if (
        not all(np.isfinite(v).all() and np.min(v) > 0 for v in [w, *x])
        or abs(w.sum() - 1) > 1.0e-10
    ):
        raise ValueError(
            "positive prices and positive normalized leaf weights required"
        )
    if not all(isinstance(k, (int, np.integer)) and 0 <= k < n for k in history):
        raise ValueError("invalid realized path")
    i, k = history
    exits = [0, i, i * n + k]
    first = []
    second = []
    third = []
    for level, idx in enumerate(exits):
        mass = w.reshape(n**level, -1)[idx]
        # Direct integration over leaf weights checks the recursive quotation.
        for lead, out in enumerate((first, second, third), 1):
            if level + lead > 4:
                continue
            conditional = mass.reshape(n**lead, -1).sum(1) / mass.sum()
            prices = x[level + lead].reshape(n**level, -1)[idx]
            out.append(conditional @ prices)
    basis = np.log(np.asarray(first[1:])) - np.log([x[1][i], x[2][exits[2]]])
    near = np.log(first[1:]) - np.log(second[:2])
    far = np.log(second[1:]) - np.log(third)
    if abs(far[0] + near[1] - np.log(first[2]) + np.log(third[0])) > 1.0e-11:
        raise ArithmeticError("inconsistent intermediate quotation")
    ratios = []
    for d in range(1, 5):
        grouped = w.reshape(n**d, -1).sum(1).reshape(-1, n)
        ratios.append(float(np.max(grouped.max(1) / grouped.min(1))))
    return {
        "reference": float(first[0]),
        "prices": np.r_[first, second, third],
        "scores": np.column_stack((basis, near, far)),
        "maximum_weight_ratio": max(ratios),
    }
