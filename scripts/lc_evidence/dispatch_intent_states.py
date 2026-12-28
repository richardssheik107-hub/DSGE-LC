"""#673. Dated physical, producer and forward levels for the four #672 paths."""
from pathlib import Path

import numpy as np

from . import dispatch_spot_states as spot
from .record import require


FILES = [*spot.FILES, Path(__file__).resolve()]
ROUTES = ('q_sc', 'q_mica', 'q_salt')
FIELDS = (*spot.FIELDS, 'producer', 'forward', *ROUTES)
titles = spot.titles


def _snapshot(m, path, i):
    """Read the extra columns from the same allocation as the audited spot row."""
    here = path[i]
    s, z = here
    n = len(s)
    row = spot._snapshot(m, here, path[i+1], None)
    del row['terms']
    row['producer'] = titles._real(z['consumption'], (n, 4))[:, 1].copy()
    for k in ('forward', *ROUTES):
        row[k] = titles._real(z[k], (n,)).copy()
    require(min(row[k].min() for k in ('producer', 'forward', *ROUTES)) > 0.,
            'Positive producer consumption, forward quote and production on each route')
    titles._same(row['q']-sum(row[k] for k in ROUTES))
    return row


def levels(t, x, v, j, prob, X, V, U, W, Z, Y):
    """Return parent and target vectors in the original 8**j address order.

    S inherits D's parent, A0 inherits A's. Each parent is expanded after
    extracting its own decisions. Quantities and prices are in model levels.
    """
    m = t.m
    require(type(j) is int and j in (1, 2) and prob.j == j and prob.inner is t and prob.m is m
            and m.e == m.late == .25 and m.pickup_r == .09375 and m.tau == .5
            and m.title_excluded == 0. and 0. < m.loss <= 1. and m.qref > 0.
            and np.array_equal(t.prob, np.full(8, .125)), 'Original BOTH tree and target clock')
    titles._layout(x, v, 0)
    titles._layout(X, V, 0, j)
    titles._layout(U, W, j, j)
    titles._layout(Z, Y, j)
    require(np.array_equal(prob.start, x[0]) and np.array_equal(X[0], x[0])
            and np.array_equal(U[0], x[j]) and np.array_equal(Z[0], X[j]),
            'All inherited coordinates of the original and announced openings')

    # Reuse #672 transitions, deferral checks and physical ledgers once.
    forest = spot.surprise.Forest(t, x, v, j)
    d = spot._path(m, x, x, v, j, 0, t.allocation, None)
    a = spot._path(m, x, X, V, j, 0, prob.allocation, 'A')
    s = spot._path(m, x, U, W, j, j, forest.allocation, 'S', d[j-1])
    a0 = spot._path(m, x, Z, Y, j, j, t.allocation, None, a[j-1])
    prior_d, prior_a = (_snapshot(m, path, j-1) for path in (d, a))
    result = {}
    for name, prior, path in (('D', prior_d, d), ('S', prior_d, s),
                              ('A', prior_a, a), ('A0', prior_a, a0)):
        parent = {k: np.repeat(prior[k], 8) for k in FIELDS}
        target = _snapshot(m, path, j)
        titles._same(parent['q']-target['previous_q'], parent['plant_stock']-target['previous_stock'])
        result[name] = parent, target
    return result
