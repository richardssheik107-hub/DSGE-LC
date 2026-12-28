"""#699. Dated market and production accounts under the signed BOTH policy."""

from contextlib import nullcontext
from pathlib import Path

import numpy as np

from . import dispatch_model as model, dispatch_titles_rows as titles
from .record import require


FILES = list(dict.fromkeys([*model.FILES, *titles.FILES, Path(__file__).resolve()]))
FIELDS = ('spot', 'output', 'stock', 'basis', 'plan', 'prior_basis', 'q', 'prev_q',
          'toll', 'prev_orders', 'orders', 'physical', 'prev_physical', 'picked', 'flex', 'gate')


def extract(t, x, v, j, install=None):
    """Return the 8**j original physical branches, ordered by parent then shock.

    The caller keeps #607 BOTH installed throughout. The additional context
    install(t, layer, j) selects the layer's production adjustment cost as
    allocation and its successor map are reconstructed. Use None for the
    original D. The first six columns are logs. All other columns are native
    quantities, and physical plant stock includes paid held lots.
    """
    require(type(j) is int and j in (1, 2), 'Registered target layer')
    titles._layout(x, v, 0)
    m = t.m
    previous = None
    levels = []
    for layer in (j - 1, j):
        with nullcontext() if install is None else install(t, layer, j):
            require(t.m is m and m.carry and m.storage and m.e == m.late == .25 and m.tau == .5
                    and m.pickup_r == .09375 and m.flex_k == m.u and m.title_excluded == 0.
                    and 0. < m.loss <= 1. and m.qref > 0.
                    and np.array_equal(t.prob, np.full(8, .125))
                    and np.array_equal(m.prob, np.full(16, .0625)), 'Preserve the registered BOTH model')
            state = x[layer]
            z = t.allocation(state, v[layer])
            zero = np.zeros(len(state))
            titles._ledger(m, state, z, zero, zero, previous)
            for k in ('spot', 'forward', 'planned'):
                value = titles._real(z[k], (len(state),))
                require((value > 0.).all(), 'Positive same-layer market levels')
            # Take the representative of each collateral pair in the original order.
            full = titles._real(m.successors(state, z), (len(state), 16, 27))
            titles._same(full[:, 1::2].reshape(-1, 27) - x[layer + 1])
            levels.append(z)
            previous = z

    p, z = levels

    def prior(name):
        return np.repeat(p[name], 8)

    growth = [np.log(z[k] / prior(k)) for k in ('spot', 'q', 'plant_stock')]
    r = np.column_stack((*growth, np.log(z['forward'] / z['spot']),
                         np.log(prior('planned') / prior('q')), np.log(prior('forward') / prior('spot')),
                         z['q'], prior('q'), z['toll'], prior('c'), z['c'], z['plant_stock'],
                         prior('plant_stock'), z['picked'], z['ds'], z['gate_out']))
    return titles._real(r, (8**j, len(FIELDS)))
