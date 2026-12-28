"""#679. Fixed-activity toll-production ceilings at two dates on the #676 paths."""
from pathlib import Path

import numpy as np

from . import dispatch_capacity_supply as supply
from .record import require


FILES = [*supply.FILES, Path(__file__).resolve()]
TOL = supply.LEDGER_TOL


def _same(*errors):
    require(all(np.isfinite(a).all() and np.max(abs(a)) <= TOL for a in errors),
            'Ordered successors, common units and original dedicated production accounts')


def _ceiling(t, state, z):
    """A positive fixed mix requires every dedicated route to fit its own share."""
    m = t.m
    ledger = supply.measure(t, state[:, :27], z)
    hours = np.column_stack([z['a_'+k] for k in supply.ROUTES])
    # T * mix_i <= usable * ded * a_i * mix_i. The binding line limits
    # the whole batch, even when another dedicated line has unused capacity.
    routes = m.usable*m.ded*hours
    upper = routes.min(axis=1)
    total = z['toll']
    _same(ledger['toll'].sum(axis=1)-total,
          ledger['toll']+ledger['toll_room_signed']-routes*m.mix,
          total-m.tau*ledger['batch'])
    require((total <= upper+TOL).all(), 'Original customer batch exceeds the fixed-mix ceiling')
    return upper, ledger


def extra(t, parent, here, next_period):
    """Return total ceilings, not remaining slots, in the same parent Q units.

    Each of the eight columns of later uses the corresponding target's
    parent production, even though the child inherits the target's output.
    The one-off unmade lot returns in every successor of S and A.
    """
    m = t.m
    x, z = here
    y, f = next_period
    n = len(x)
    require(n > 0 and x.shape == (n, 27) and y.shape in ((8*n, 27), (8*n, 28))
            and np.array_equal(t.prob, np.full(8, .125)), 'Eight ordered children per target')
    scale = supply._real(parent['q'], (n,), 'parent output')
    mix = supply._real(m.mix, (3,), 'dedicated mix')
    require(scale.min() > 0. and mix.min() > 0. and abs(mix.sum()-1.) <= TOL
            and 0. < m.ded < 1. and 0. < m.tau <= 1., 'Common positive scale and fixed toll shares')
    if hasattr(m, 'shares'):
        _same(supply._real(m.shares, (3,), 'route shares')-m.other-m.ded*mix)
    full = supply._real(m.successors(x, z), (n, 16, 27), 'original successor states')
    _same(x[:, 4]-scale, full[:, 1::2].reshape(8*n, 27)-y[:, :27],
          y[:, 4]-np.repeat(z['q'], 8))
    now, current = _ceiling(t, x, z)
    later, future = _ceiling(t, y, f)
    carried = np.repeat(current['defer'], 8)
    _same(current['backlog'], future['defer'], future['backlog']-carried,
          y[:, 27]-carried if y.shape[1] == 28 else carried)
    result = dict(now=now/scale, later=later.reshape(n, 8)/scale[:, None])
    require(all(np.isfinite(a).all() and a.min() > 0. for a in result.values()),
            'Finite ceilings in preceding production units')
    return result
