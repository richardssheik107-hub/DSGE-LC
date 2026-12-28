"""#694. Observed plant-stock balance per current and previous month's output."""

from pathlib import Path

import numpy as np

from . import dispatch_defer_stock as survey, dispatch_round_inputs as rounding
from .record import require


FILES = list(dict.fromkeys([*rounding.FILES, *survey.FILES, Path(__file__).resolve()]))


def _bounds(values):
    levels, half = values[:, ::2].T, values[:, 1::2].T
    require(np.isfinite(values).all() and (half > 0.).all() and (levels > half).all(),
            'Finite positive levels and printed half-steps inside levels')
    lo, hi = levels - half, levels + half
    require(np.isfinite(hi).all() and (lo > 0.).all() and (lo < levels).all() and (levels < hi).all(),
            'Distinct finite endpoints with positive production denominators')
    prev_q, q, prev_stock, stock = levels
    prev_q_lo, q_lo, prev_stock_lo, stock_lo = lo
    prev_q_hi, q_hi, prev_stock_hi, stock_hi = hi
    change = stock - prev_stock
    change_lo, change_hi = stock_lo - prev_stock_hi, stock_hi - prev_stock_lo
    net_lo, net_hi = q_lo - change_hi, q_hi - change_lo

    # Q in the numerator and denominator of the current ratio is the same level.
    current_corners = 1. - np.stack([change_lo / q_lo, change_lo / q_hi,
                                      change_hi / q_lo, change_hi / q_hi])
    prior_corners = np.stack([net_lo / prev_q_lo, net_lo / prev_q_hi,
                              net_hi / prev_q_lo, net_hi / prev_q_hi])
    return dict(
        current=np.column_stack((1. - change / q, current_corners.min(0), current_corners.max(0))),
        prior=np.column_stack(((q - change) / prev_q, prior_corners.min(0), prior_corners.max(0))),
    )


def observed(base, truth, dates):
    """Return two (22, 3) arrays in signed target order, with center, low, high columns.

    ``base`` is the delivery workspace. ``truth`` uses the original P, Q, stock,
    basis log measures. Both ratios use stock-balance net exit, including any
    storage loss in the balance. Bounds use one displayed half-step per level.
    Bounds are marginal by month, with adjacent rows sharing stock endpoints.
    """
    days = tuple(dates)
    n = survey.N
    require(len(days) == n and days == tuple(survey.prior.market.DATES), 'Original ordered 22-date roster')
    target = survey._array(truth, (n, 4), 'Complete finite observation panel')
    a, b = [rounding.levels(Path(base).parent, edition, days) for edition in ('A', 'B')]
    require(tuple(a) == days and tuple(b) == days and a == b, 'Same ordered levels and half-steps in A and B')
    values = survey._array(np.asarray(list(a.values())), (n, 8), 'Complete signed physical levels')
    result = _bounds(values)
    prev_q, q, prev_stock, stock = values[:, ::2].T
    require(np.allclose(np.column_stack((np.log(q / prev_q), np.log(stock / prev_stock))),
                        target[:, 1:3], atol=survey.EPS, rtol=0.), 'Signed output and stock changes match truth')
    independent = survey._survey(base, target)
    fresh = np.column_stack(((stock - prev_stock) / prev_q, result['prior'][:, 0]))
    require(np.allclose(fresh, independent, atol=survey.EPS, rtol=0.) and
            np.allclose(result['current'][:, 0], independent[:, 1] / np.exp(target[:, 1]),
                        atol=survey.EPS, rtol=0.), 'Both outflow ratios reconcile to the #661 survey')
    for block in result.values():
        mid, low, high = block.T
        require(np.isfinite(block).all() and (low <= mid).all() and (mid <= high).all(),
                'Finite ordered outflow intervals')
    return result
