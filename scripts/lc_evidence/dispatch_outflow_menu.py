"""#694. Parent-by-parent accounting for #690's unscaled signed menus."""
from pathlib import Path

import numpy as np

from .dispatch_contingent_rows import FIELDS, FILES as ROW_FILES
from .record import require


FILES = [*ROW_FILES, Path(__file__).resolve()]


def _same(a, b, message):
    require(np.isfinite(a).all() and np.isfinite(b).all() and
            np.max(np.abs(a-b)) <= 1.e-10, message)


def check(z, axis):
    """Return equal-parent mean log uplift and mean absolute menu/midpoint.

    A row of eight successors shares one posted pair. The sign labels the
    innovation, not the size ranking of the two schedules. The log uplift
    compares selected-denominator and midpoint-denominator growth on the
    same outcomes, without imposing an optimality or discounting test.
    """
    require(type(axis) is int and axis in (0, 1), 'Demand or material innovation')
    require(isinstance(z, dict) and set(z) == set(FIELDS), 'Native #690 monthly fields')
    n = np.size(z['plan'])
    require(n in (64, 512) and all(isinstance(a, np.ndarray) and a.shape == (n,)
            and a.dtype.kind in 'fiu' and np.isfinite(a).all() for a in z.values()),
            'One complete finite monthly grid')
    data = {k: a.astype(float, copy=False).reshape(-1, 8) for k, a in z.items()}
    for k in ('prev_q', 'prev_physical', 'prev_orders', 'plan', 'menu', 'picked'):
        _same(data[k], data[k][:, :1], 'Common parent quantity: '+k)
    for k in ('plan', 'selected', 'q', 'forecast', 'picked', 'flex', 'gate'):
        require((data[k] > 0.).all(), 'Positive quantity: '+k)

    # Collateral signs have already been paired. Demand varies slowest,
    # common material next, leaving two addresses per sign combination.
    positive = (np.arange(8) & (4 >> axis)) != 0
    plan, menu = data['plan'][:, 0], data['menu'][:, 0]
    require((plan > abs(menu)).all(), 'Both schedules strictly positive')
    selected = data['selected']
    _same(selected[:, positive], (plan+menu)[:, None], 'Positive-sign schedule')
    _same(selected[:, ~positive], (plan-menu)[:, None], 'Negative-sign schedule')

    ratio = abs(menu)/plan
    # Avoid cancellation at a nearly coincident pair and at a nearly zero
    # schedule. The latter uses the actual small difference in native units.
    small = ratio < .5
    uplift = np.empty_like(ratio)
    uplift[small] = -.5*np.log1p(-ratio[small]**2)
    large = ~small
    uplift[large] = -.5*(np.log((plan[large]-abs(menu[large]))/plan[large])
                         + np.log1p(ratio[large]))
    for k in ('q', 'forecast'):
        numerator = np.log(data[k])
        realized = (numerator-np.log(selected)).mean(axis=1)
        posted = (numerator-np.log(data['plan'])).mean(axis=1)
        _same(realized-posted, uplift, 'Conditional Jensen identity: '+k)

    _same(data['gate'], data['picked']+data['flex'], 'Branch gate accounting')

    def gap(a):
        return a[:, positive].mean(axis=1)-a[:, ~positive].mean(axis=1)

    _same(gap(data['gate']), gap(data['flex']), 'Only flexible dispatch can vary with the sign')
    return float(uplift.mean()), float(ratio.mean())
