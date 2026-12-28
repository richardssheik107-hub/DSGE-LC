"""#708. Frozen market, native production and bulletin targets for dated sequences."""

from pathlib import Path

import numpy as np

from . import (dispatch_contingent_rows as market, dispatch_defer_stock as stock,
               dispatch_intent_clock as clock, dispatch_joint_trace as trace,
               dispatch_native_observed as native, dispatch_quarter_release as quarter, postholiday)
from .record import require


DAYS = native.DAYS
FIELDS = (*market.MARKET, *native.ROUTES, 'days', 'plan', 'primary')
FILES = list(dict.fromkeys([*market.FILES, *stock.FILES, *clock.FILES, *trace.FILES, trace.PUBLIC,
                            *native.FILES, *quarter.FILES, *postholiday.PUBLIC,
                            Path(postholiday.__file__).resolve(), Path(__file__).resolve()]))


def _episodes(values, before_month):
    events, sources, _, _ = postholiday.ledger()
    august = '2025-08'
    i = DAYS.index(august)
    require(events[august]['survey'] == 'lc202508' and
            all(events[august][k] == '1' for k in ('orders', 'feed', 'restart', 'new_line', 'switch')),
            'Retain the public August event and its separate mechanisms')
    require(values['sc'][i] > 0. and values['mica'][i] < 0. and
            values['output'][i] > values['plan'][i], 'August native divergence and steel production above plan')

    # The prior month's realized output and the current plan share a bulletin.
    # Public dates are printed dates. The signed clock checks score-day order.
    dates = {'lc202507': '2025-08-08', 'lc202508': '2025-09-04', 'lc202603': '2026-03-31',
             'lc202604': '2026-05-04', 'lc202605': '2026-06-05', 'lc202606': '2026-07-05'}
    require(all(sources[key]['published'][:10] == date for key, date in dates.items()),
            'Same public bulletin clock for August and April through June')
    for month in (august, '2026-04', '2026-05', '2026-06'):
        parent = quarter.previous(month)
        stamp = dates['lc' + parent.replace('-', '')]
        require(before_month[DAYS.index(month)] == (stamp < month + '-01'),
                'Signed plan month agrees with the public printed bulletin clock')


def targets(base, root) -> dict[str, np.ndarray]:
    """Return monthly columns on all 22 signed target dates, in one common order.

    ``days`` is the addition that converts a natural-month quantity change
    into a daily change. The output and plan remain monthly steel logs.
    ``primary`` is the log growth of summed native production. Route columns
    are each route's own growth, so their unweighted sum is not ``primary``.
    """
    require(len(DAYS) == len(set(DAYS)) == 22 and DAYS == tuple(trace.market.DATES) == tuple(clock.DAYS),
            'Same full target calendar as #690, #698 and #707')
    base, root = Path(base), Path(root)
    truth = stock._array(trace.load(root)[0], (22, 4), 'Complete frozen monthly market targets')
    stock._survey(base, truth)
    intent = clock.observed(base)
    steel = stock._array(intent['steel'], (22,), 'Complete steel output targets')
    require(np.allclose(steel, truth[:, 1], rtol=0., atol=stock.EPS), 'Same steel output definition as #690')
    route = stock._array(native.observed(base), (22, 3), 'Complete own-route targets')
    additive = native.clock.observed(base)
    require(tuple(additive) == native.clock.FIELDS, 'Original three native contributions')
    primary = np.column_stack([additive[k] for k in native.clock.FIELDS]).sum(1)

    columns = (*truth.T, *route.T, quarter.adjustments(DAYS), intent['plan'], primary)
    result = {key: stock._array(value, (22,), 'Complete finite target column').copy()
              for key, value in zip(FIELDS, columns, strict=True)}
    prior = intent['prior']
    require(isinstance(prior, np.ndarray) and prior.shape == (22,) and prior.dtype.kind == 'b',
            'Full signed month-start clock')
    _episodes(result, prior)
    return result
