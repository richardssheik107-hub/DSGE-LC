"""#676. Parent, target and eight individual successor levels on the #672 paths."""
from pathlib import Path

import numpy as np

from . import dispatch_spot_states as spot
from .record import require


FILES = [*spot.FILES, Path(__file__).resolve()]
FIELDS = ('q', 'spot', 'forward', 'inv', 'plant_stock', 'held', 'client', 'earmarked',
          'ds', 'picked', 'U', 'producer')
FUTURE = ('spot', 'U', 'inv', 'producer')
titles = spot.titles


def _read(node, fields):
    state, z = node
    n = len(state)
    producer = titles._real(z['consumption'], (n, 4))[:, 1]
    result = {k: titles._real(producer if k == 'producer' else z[k], (n,)).copy() for k in fields}
    require(min(result['spot'].min(), producer.min()) > 0. and result['U'].min() >= 0.
            and ('forward' not in result or result['forward'].min() > 0.),
            'Positive price and producer consumption, nonnegative urgency charge')
    return result


def levels(t, x, v, j, prob, X, V, U, W, Z, Y, *, extra=None):
    """Return {arm: (parent, target, future)} in original physical units.

    Parent rows are repeated once per target. Future rows are flat, with
    each target's eight successors consecutive. No expectations are taken.
    S retains D's earlier decisions and A0 retains A's earlier decisions.
    """
    m = t.m
    require(type(j) is int and j in (1, 2) and prob.j == j and prob.inner is t and prob.m is m
            and m.e == m.late == .25 and m.pickup_r == .09375 and m.tau == .5
            and m.title_excluded == 0. and 0. < m.loss <= 1. and m.qref > 0.
            and np.array_equal(t.prob, np.full(8, .125)), 'Original BOTH model and target date')
    titles._layout(x, v, 0)
    titles._layout(X, V, 0, j)
    titles._layout(U, W, j, j)
    titles._layout(Z, Y, j)
    require(np.array_equal(prob.start, x[0]) and np.array_equal(X[0], x[0])
            and np.array_equal(U[0], x[j]) and np.array_equal(Z[0], X[j]),
            'Complete inherited target states and common opening')

    forest = spot.surprise.Forest(t, x, v, j)
    d = spot._path(m, x, x, v, j, 0, t.allocation, None)
    a = spot._path(m, x, X, V, j, 0, prob.allocation, 'A')
    s = spot._path(m, x, U, W, j, j, forest.allocation, 'S', d[j-1])
    a0 = spot._path(m, x, Z, Y, j, j, t.allocation, None, a[j-1])
    prior_d, prior_a = (_read(path[j-1], FIELDS) for path in (d, a))
    result = {}
    for arm, prior, path in (('D', prior_d, d), ('S', prior_d, s),
                             ('A', prior_a, a), ('A0', prior_a, a0)):
        parent = {k: np.repeat(v, 8) for k, v in prior.items()}
        target = _read(path[j], FIELDS)
        future = _read(path[j+1], FUTURE)
        titles._same(parent['q']-path[j][0][:, 4], parent['inv']-path[j][0][:, 18],
                     np.repeat(target['inv'], 8)-path[j+1][0][:, 18],
                     target['q']+m.loss*parent['plant_stock']-target['plant_stock']
                     -target['ds']-target['picked'])
        result[arm] = parent, target, future
        if extra is not None:
            result[arm] += (extra(t, parent, path[j], path[j+1]),)
    return result
