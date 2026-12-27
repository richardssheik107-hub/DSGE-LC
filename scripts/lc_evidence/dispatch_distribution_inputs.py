"""#644. Recover the complete target transition distribution in signed branch order."""

from contextlib import closing
from pathlib import Path

import numpy as np

from . import dispatch_clock_inputs as inputs, dispatch_clock_path as path
from .record import require


market = inputs.market
ARMS = ('identity', 'both')
FILES = list(dict.fromkeys([*inputs.FILES, *path.FILES, Path(__file__).resolve()]))


def _pair(t, k, j, x, v):
    conditioned, _ = path.extract(t, k, j, x, v)
    levels = {}
    for i in (j - 1, j):
        allocation = t.allocation(x[i], v[i])
        levels[i] = market.levels(allocation, market.model.observed(t.m, allocation))
    changes, = market.market.transitions(levels, j, 1)
    require(changes.shape == (8**j, 4) and np.isfinite(changes).all(), 'Complete target branches per pair')
    by_parent = changes.reshape(8**(j - 1), 8, 4)
    demand = t.m.eps[1::2, 0]
    recovered = np.stack([by_parent[:, demand == sign].mean((0, 1)) for sign in (-1., 1.)])
    np.testing.assert_allclose(recovered, conditioned, atol=path.STATE, rtol=0.,
                               err_msg='Target sign means match the signed pair')
    np.testing.assert_allclose(changes.mean(0), conditioned.mean(0), atol=path.STATE, rtol=0.,
                               err_msg='All branches match the signed pair mean')
    return changes


def recover(base, root, rule):
    """Return 22 ordered private branch matrices per arm, with rows in (pair, history) order."""
    days = tuple(market.DATES)
    require(len(days) == 22 and days == tuple(sorted(set(days))), 'Registered #608 dates in order')
    result = {arm: [] for arm in ARMS}
    with closing(inputs.generate(base, root, rule)) as cases:
        for day in days:
            layer = market.market.opening(day)[1] - 1
            pieces = {arm: [] for arm in ARMS}
            for pair in range(8):
                item = next(cases, None)
                require(item is not None, 'Missing signed date and pair')
                date, k, j, t, first, second = item
                require((date, k, j) == (day, pair, layer) and j in (1, 2), 'Ordered signed date, pair and layer')
                for arm, tree in zip(ARMS, (first, second), strict=True):
                    with market.model.installed(t, arm):
                        pieces[arm].append(_pair(t, k, j, *tree))
            for arm, rows in pieces.items():
                result[arm].append(np.concatenate(rows, axis=0))
        require(next(cases, None) is None, 'Extra signed date or pair')
    return result
