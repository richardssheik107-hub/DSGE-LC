"""#659. Independent terminal and feasibility checks on the two collateral faces."""
from pathlib import Path

import numpy as np

from . import dispatch_leaf as terminal, live_cap_book as plant
from .record import ROOT, require


REG = ROOT / 'references/lc_evidence_dispatch_defer_20261228.json'
FILES = list(dict.fromkeys([*terminal.FILES, *plant.FILES, REG, Path(__file__).resolve()]))
credit = terminal.credit
peak, combine = terminal.peak, credit.combine
TOL = credit.T['raw']


def _layout(X, V, lower):
    depth = len(X) - 1
    require(depth in (2, 3) and len(V) == depth + 1, 'Registered deferral horizon')
    require(X[0].ndim == 2 and len(X[0]) > 0, 'Nonempty opening layer')
    roots = len(X[0])
    for j, (x, v) in enumerate(zip(X, V, strict=True)):
        for a, width in ((x, 28 if j == 1 else 27), (v, 33 if j == 0 else 32)):
            require(a.shape == (roots * 8 ** j, width) and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
                    'Complete finite deferral layers')
    require(lower.shape == X[0].shape and lower.dtype.kind in 'fiu' and np.isfinite(lower).all(),
            'Each opening has a signed lower collateral face')
    return depth


def _amount(z, name, n):
    a = np.asarray(z[name])
    require(a.shape in ((), (n,)) and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
            'Finite deferral quantity')
    return np.broadcast_to(a, (n,))


def _faces(t, x, v, z, j):
    m, p = t.m, t.m.p
    upper = (1. - m.e) * (1. - m.late)
    defer, backlog = (_amount(z, k, len(x)) for k in ('defer', 'backlog'))
    c1, due = x[:, 5], x[:, 19]
    c2 = (due - (1. - m.late) * c1) / m.late
    fresh = (1. - m.e) * due + backlog - defer
    reserve = m.e * ((1. - m.late) * z['c'] + m.late * c1) / p.inventory_survival
    batch = fresh + reserve
    capacity = x[:, 6] + x[:, 9:11] @ p.ramp_weights
    activity, quantity, customer = (np.column_stack([z[k + '_' + route] for route in plant.ROUTES])
                                    for k in ('a', 'q', 'toll'))
    own = quantity - customer
    cells = np.column_stack((m.usable * m.other * activity - own,
                             m.usable * m.ded * m.mix * activity - customer))
    dual = v[:, 26:32] * m.c0.spot
    errors = {k: peak(a) for k, a in plant.complementarity(cells, dual).items()}
    errors.update(capacity_space=peak(z['space'] - cells), capacity_dual=peak(z['mult'] - dual))

    # The other audit checks full cash. Here reconstruct only the headroom
    # needed at the original D consumption cap using current invoice timing.
    proxy = x[:, :27].astype(float, copy=True)
    proxy[:, 19] = fresh / (1. - m.e)
    charge = p.storage_linear * z['held'] + .5 * m.flex_k * np.maximum(z['ds'] - m.c0.flexible, 0.) ** 2
    limit = credit.capacity(m, proxy, z) - charge
    floors = np.asarray(p.debt_floors)
    room = z['next_bonds'][:, :3] - floors
    inherited_room = x[:, 11:14] - floors
    positions = np.column_stack((v[:, 24:26], -v[:, 24:26].sum(axis=1)))
    old_pos = np.column_stack((x[:, 14:16], -x[:, 14:16].sum(axis=1)))
    collateral = p.collateral_bar * np.exp(x[:, 3])
    margin = z['bond_price'] * z['next_bonds'][:, 3] - collateral * z['spot'] * abs(positions[:, 2])
    wealth = -x[:, 11:14].sum(axis=1) + old_pos[:, 2] * (z['spot'] - x[:, 16])
    survived = p.inventory_survival * x[:, 18]
    urgency = m.share * (z['q'] - reserve - z['inv']) - (1. - m.share) * survived
    hurry = z['hurry']
    errors.update(debt_floor=peak(np.minimum(room[:, 2], 0.)),
                  debt_inherited=peak(np.minimum(inherited_room, 0.)),
                  inventory_floor=peak(np.minimum(z['inv'], 0.)),
                  rush=peak(hurry - np.maximum(urgency, 0.), hurry * (hurry - urgency), z['U'] - m.u * hurry),
                  no_charge=peak(np.where(urgency <= 0., z['U'], 0.)),
                  position_columns=peak(z['h'] - positions), clearing=peak(z['h'].sum(axis=1)),
                  bond_clear=peak(z['next_bonds'].sum(axis=1)), collateral_rule=peak(z['collateral'] - collateral),
                  defer_box=peak(np.minimum(defer, 0.), np.maximum(defer - upper * c1, 0.),
                                 np.minimum(backlog, 0.), np.maximum(backlog - upper * c2, 0.)),
                  defer_off_stage=peak(defer if j != 0 else np.zeros_like(defer),
                                       backlog if j != 1 else np.zeros_like(backlog)))
    if t.mode == 'near':
        errors.update(volume=peak(np.maximum(abs(positions) - t.volume, 0.)),
                      old_limit=peak(np.maximum(abs(old_pos) - t.volume, 0.)))

    shipped = z['q'] + survived - z['inv']
    strict = dict(
        cohorts=min(c1.min(), c2.min(), due.min()), fresh=float(fresh.min()),
        reserving=min(reserve.min(), z['client'].min(), z['earmarked'].min()),
        unassigned=float((z['q'] - batch).min()),
        own_batch=float(((1. - m.tau) * batch).min()),
        residual=float(((1. - m.share) * (shipped - reserve) - m.tau * fresh).min()),
        delivery=min(z[k].min() for k in ('ds', 'picked', 'gate_out', 'plant_stock')),
        price=min(z[k].min() for k in ('spot', 'forward', 'bond_price', 'flex_price', 'w', 'pb')),
        production=min(z[k].min() for k in ('nd', 'yb', 'output')),
        processing=min((z['fee'] - m.share * z['U']).min(), (z['spot'] - m.share * z['U']).min()),
        plant=min(own.min(), customer.min(), activity.min(), (capacity[:, None] - activity).min(),
                  z['q'].min(), z['toll'].min(), z['j'].min(), z['c'].min(), z['planned'].min()),
        material=min((p.m_bar * np.exp(x[:, 1])).min(), z['raw_buy'].min(), z['raw_use'].min(),
                     (1. + x[:, 25:27]).min(), (1. + z['raw_end']).min()),
        consumption=float(z['consumption'].min()), consumption_cap=float(limit.min()),
        debt_W=float(room[:, 0].min()), debt_I=float(room[:, 1].min()),
        collateral=float(margin.min()), wealth=float(wealth.min()),
    )
    counts = dict(nodes=len(x), downstream_binding=int((abs(room[:, 2]) <= TOL).sum()),
                  inventory_zero=int((abs(z['inv']) <= TOL).sum()),
                  cell_binding=int((abs(cells) <= TOL).sum()))
    return errors, strict, counts


def audit(problem, X, V):
    """Return maximum violations, strictly positive margins and node counts.

    Audit both inherited root faces, plus the low sibling of every stored
    current collateral sign. The edges audit owns the dynamic equations and
    the full physical and financial books.
    """
    lower = np.asarray(problem.lower)
    depth = _layout(X, V, lower)
    t, m = problem.inner, problem.inner.m
    sigma, rho = m.p.shock_scales[3], m.p.shock_persistence[3]
    require(t.closure == 'worker' and t.mode in ('near', 'free') and not t.extra
            and m.late == m.e == .25 and m.pickup_r == .09375 and m.title_excluded == 0.
            and np.isfinite([sigma, rho]).all() and sigma > 0. and 0. <= rho < 1.,
            'Original #607 BOTH closure and collateral law')
    gap = X[0][:, 3] - lower[:, 3]
    require((gap >= 0.).all(), 'Ordered root collateral faces')
    maxima = {'initial': peak(np.delete(X[0] - lower, 3, axis=1), np.maximum(0., 2. * sigma - gap))}
    minima, counts = {}, {'roots': int(len(lower)), 'terminal_nodes': 0, 'collateral_twins': 0}
    for j, (saved, v) in enumerate(zip(X, V, strict=True)):
        if j:
            ancestor_gap = np.repeat(rho * gap, 8 ** j)
            # Each low parent also inherits all prior low innovations.
            # The current low innovation is applied to its sibling below.
            gap = rho * gap + 2. * sigma
        for start in range(0, len(v), 768):
            s = slice(start, start + 768)
            control = v[s]
            for root_low in (False, True):
                representative = saved[s].astype(float, copy=True)
                if root_low:
                    if j == 0:
                        representative = lower[s].copy()
                    else:
                        representative[:, 3] -= ancestor_gap[s]
                variants = [representative]
                if j:
                    sibling = representative.copy()
                    sibling[:, 3] -= 2. * sigma
                    variants.append(sibling)
                    counts['collateral_twins'] += len(sibling)
                allocations = []
                for state in variants:
                    z = problem.allocation(state, control)
                    errors, strict, tally = _faces(t, state, control, z, j)
                    if j == depth:
                        combine(errors, terminal.leaf(t, state, control, z))
                        counts['terminal_nodes'] += len(state)
                    combine(maxima, errors)
                    combine(minima, strict, True)
                    for k, n in tally.items():
                        counts[k] = counts.get(k, 0) + n
                    allocations.append(z)
                if j < depth and not root_low:
                    a = allocations[0]
                    nxt = X[j + 1][8 * start:8 * (start + len(representative))]
                    nxt = nxt.reshape(len(representative), 8, -1)
                    combine(maxima, {
                        'inherited': peak(nxt[:, :, 11:14] - a['next_bonds'][:, None, :3],
                                          nxt[:, :, 14:16] - a['h'][:, None, :2],
                                          nxt[:, :, 16] - a['forward'][:, None]),
                        'stock_link': peak(nxt[:, :, 18] - a['inv'][:, None]),
                    })
                if j:
                    a, b = allocations
                    combine(maxima, {'pair': peak(*(np.asarray(a[k]) - np.asarray(b[k])
                                                     for k in a if k != 'collateral'))})
    return maxima, minima, counts
