"""#660. Replay #656 warehouse and contract quantities before any averaging."""

from contextlib import closing
from pathlib import Path

import numpy as np

from . import dispatch_joint_trace as trace
from .record import read, require


clock = trace.dist.clock
market = trace.market
FILES = list(dict.fromkeys([*trace.FILES, *clock.inputs.FILES, *clock.path.FILES,
                            trace.PUBLIC, Path(__file__).resolve()]))
QUOTES = 4
FLOW_END = QUOTES + len(trace.FIELDS)
CURRENT_END = FLOW_END + len(trace.MEASURES)
WIDTH = CURRENT_END + len(trace.MEASURES)


def _error(delta, limit, name):
    require(np.isrealobj(delta) and np.isfinite(delta).all(), f'Finite {name}')
    peak = float(np.abs(delta).max())
    require(peak <= limit, name)
    return peak


def _ledger(m, parent, child, state, older, copies, unit):
    """Rebuild dated cohorts and stock for each original child individually."""
    a, e, late, r = m.loss, m.e, m.late, m.pickup_r
    require(0. < a <= 1. and e == late == .25 and r in (0., .09375), 'Frozen dispatch account')
    require(unit.shape == (len(state),) and np.isfinite(unit).all() and (unit > 0).all(),
            'Positive production at each target parent')

    def prev(key):
        return np.repeat(parent[key], copies)

    c1, c2 = prev('c'), np.repeat(older, copies)
    q, c, inv = (child[key] for key in ('q', 'c', 'inv'))
    due = (1 - late) * c1 + late * c2
    next_due = (1 - late) * c + late * c1
    held, old_held = r * c1, r * c2
    picked = (1 - late - r) * c1 + (late + a * r) * c2
    previous_stock = prev('inv') + e * due / a + old_held
    reserve = e * next_due / a
    plant = inv + reserve + held
    batch = (1 - e) * due + reserve
    gate = child['ds'] + picked
    loss = (1 - a) * previous_stock
    old_backlog = c1 + late * c2 + old_held
    new_backlog = c + late * c1 + held
    route_q = child['q_sc'] + child['q_mica'] + child['q_salt']

    checks = {
        'inherited production, plan, orders and inventory':
            [state[:, 4] - prev('q'), state[:, 5] - c1, state[:, 17] - prev('planned'),
             state[:, 18] - prev('inv'), state[:, 19] - due, prev('due_next') - due],
        'dated pickup and order balance':
            [child['due'] - due, child['due_next'] - next_due, child['held'] - held,
             child['held_old'] - old_held, prev('held') - old_held, child['picked'] - picked,
             old_backlog + c - picked - (1 - a) * old_held - new_backlog],
        'warehouse titles and physical gate':
            [prev('plant_stock') - previous_stock, child['plant_stock'] - plant,
             child['earmarked'] - (1 - m.tau) * reserve, child['client'] - m.tau * reserve,
             child['gate_out'] - gate, plant - previous_stock - (q - gate - loss)],
        'production batches and routes': [child['batch_new'] - batch, child['unassigned'] - (q - batch), q - route_q],
    }
    peak = max(_error(np.asarray(residuals) / unit, trace.EPS, name) for name, residuals in checks.items())
    # Copy the level definitions in the archive, after independently checking
    # the quantities above. Log levels have no production denominator.
    require((child['spot'] > 0).all() and (child['forward'] > 0).all(), 'Positive archived quotes')
    amounts = dict(q=q, batch=child['batch_new'], unassigned=child['unassigned'], due=child['due'],
                   picked=child['picked'], flex=child['ds'], loss=(1 - a) * prev('plant_stock'),
                   stock=child['plant_stock'] - prev('plant_stock'), free_end=inv, c=c,
                   planned=child['planned'], q_sc=child['q_sc'], q_mica=child['q_mica'],
                   q_salt=child['q_salt'], level=child['plant_stock'])
    levels = {key: value / unit for key, value in amounts.items()}
    levels.update(logspot=np.log(child['spot']), logbasis=np.log(child['forward'] / child['spot']))
    return np.column_stack([levels[k] for k in trace.MEASURES]), peak


def _pair(t, x, v, j):
    """Return the archived rows after checking the full next-step kernel."""
    a, b = (t.allocation(x[i], v[i]) for i in (j - 1, j))
    unit = np.repeat(a['q'], 8)
    current, err0 = _ledger(t.m, a, b, x[j], x[j - 1][:, 5], 8, unit)

    full = clock.path.timed.transition(t, x[j], b)
    require(full.shape == (8**j, 16, 27), 'All original next-period branches')
    err1 = _error(full - t.m.successors(x[j], b), clock.path.STATE, 'Original next-period states')
    err2 = _error(full[:, 1::2].reshape(-1, 27) - x[j + 1], clock.path.STATE, 'Ordered archived next-period states')
    states = full.reshape(-1, 27)
    future = t.allocation(states, np.repeat(v[j + 1], 2, axis=0))
    following, err3 = _ledger(t.m, b, future, states, x[j][:, 5], 16, np.repeat(unit, 16))
    err4 = _error(following[::2] - following[1::2], trace.EPS, 'Allocation agreement across collateral twins')
    expected = following[1::2].reshape(len(current), 8, -1).mean(1)
    # The eight representatives are the ones the source actually archived.
    audited = t.allocation(x[j + 1], v[j + 1])
    saved, err5 = _ledger(t.m, b, audited, x[j + 1], x[j][:, 5], 8, np.repeat(unit, 8))
    err6 = _error(saved - following[1::2], trace.EPS, 'Recorded representative quantities')

    levels = {j - 1: market.levels(a, a['plant_stock']), j: market.levels(b, b['plant_stock'])}
    quotes, = market.market.transitions(levels, j, 1)
    fields = trace.flow.extract(t, x, v, j)
    rows = np.column_stack((quotes, *(fields[name] for name in trace.FIELDS), current, expected))
    return rows, max(err0, err1, err2, err3, err4, err5, err6)


def _mechanism(months, pickup):
    changes = np.asarray([[trace.paired(z[:, FLOW_END:CURRENT_END]), trace.paired(z[:, CURRENT_END:])]
                          for z in months])
    return trace.reduce_contrasts(changes, pickup)


def verify(base, root, truth, series):
    """Replay signed #643 trees against the complete #656 trace.load output.

    The return counts arm/rule combinations, dates, opening trees, target
    addresses and their original sixteen-way next-period children. The peak
    covers absolute state, parent-production-scaled quantity and log-quote
    discrepancies at their original tolerances. No dated amounts are returned.
    """
    days = tuple(market.DATES)
    arms, rules = tuple(clock.ARMS), tuple(trace.dist.pool.RULES)
    require(len(days) == len(set(days)) == 22 and len(arms) == 2 and len(rules) == 4 and
            tuple(sorted(days)) == days and tuple(clock.inputs.RULES) == rules,
            'Original 22-month calendar and eight arm/rule combinations')
    require(isinstance(truth, np.ndarray) and truth.shape == (len(days), QUOTES) and
            truth.dtype.kind in 'fiu' and np.isfinite(truth).all(), 'Complete signed #656 observations')
    prior = read(trace.PUBLIC)
    trace.verify(prior)
    keys = {f'{arm}_{rule}' for arm in arms for rule in rules}
    require(set(series) == set(prior['series']) == keys, 'All signed #656 series')
    layers = tuple(market.market.opening(d)[1] - 1 for d in days)
    require(layers.count(2) == 1 and layers.count(1) == 21, 'Original target layers')
    for key, months in series.items():
        require(len(months) == len(days), 'Complete dates for each signed #656 series')
        for z, j in zip(months, layers, strict=True):
            require(isinstance(z, np.ndarray) and z.shape == (8 ** (j + 1), WIDTH) and
                    z.dtype.kind in 'fiu' and np.isfinite(z).all(), 'Complete archive in pair and branch order')
        pickup = 0. if key.startswith('identity_') else .09375
        require(_mechanism(months, pickup) == prior['series'][key]['mechanism'], 'Recompute frozen mechanism table')

    trees = roots = children = 0
    error = 0.
    for rule in rules:
        with closing(clock.inputs.generate(base, root, rule)) as cases:
            for ix, (date, j) in enumerate(zip(days, layers, strict=True)):
                n = 8**j
                for k in range(8):
                    item = next(cases, None)
                    require(item is not None, 'Missing signed opening tree')
                    d, pair, layer, t, first, second = item
                    require((d, pair, layer) == (date, k, j), 'Original signed opening order and target layer')
                    for arm, (x, v) in zip(arms, (first, second), strict=True):
                        with market.model.installed(t, arm):
                            clock.path.extract(t, k, j, x, v)
                            rows, peak = _pair(t, x, v, j)
                        archived = series[f'{arm}_{rule}'][ix][k * n:(k + 1) * n]
                        error = max(error, peak, _error(rows - archived, trace.EPS, 'Rebuilt rows match original archive'))
                        trees += 1
                        roots += n
                        children += 16 * n
            require(next(cases, None) is None, 'Unexpected signed opening tree')
    return dict(arms=len(keys), months=len(days), trees=trees, roots=roots, children=children, error=error)
