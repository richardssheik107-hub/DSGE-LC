"""#735. Matched #608/#656 observations and solver faces on a four-date D tree."""
from pathlib import Path

import numpy as np

from . import live_quota
from .record import require


FILES = [*live_quota.FILES, Path(__file__).resolve()]
FIELDS = ('log_spot', 'log_output', 'log_stock', 'log_basis', 'log_plan')
CELLS = tuple(owner+'_'+route for owner in ('own', 'toll') for route in ('sc', 'mica', 'salt'))


def _layout(x, v, layers):
    require(len(x) == len(v) == 5, 'Four dynamic dates and terminal layer')
    for j in layers:
        for a, width in ((x[j], 27), (v[j], 32)):
            require(a.shape == (8**j, width) and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
                    'Finite real states and controls in original address order')


def observables(t, x, v, j):
    """One row per target history. Inputs may be real off-solution tangent trials.

    Each denominator is computed from that history's own parent allocation.
    The last column is last month's plan for the current month over last
    month's output. No observed target, annualization or percentage scaling.
    """
    require(j in (1, 2) and t.m.title_excluded == 0., 'Original physical target dates')
    _layout(x, v, (j-1, j))
    prior, now = (t.allocation(x[d], v[d]) for d in (j-1, j))
    keys = ('spot', 'q', 'plant_stock')
    before = np.repeat(np.column_stack([prior[k] for k in keys]), 8, axis=0)
    after = np.column_stack([now[k] for k in keys])
    plan = np.repeat(prior['planned'], 8)
    levels = np.column_stack((before, after, now['forward'], plan))
    require(np.isfinite(levels).all() and levels.min() > 0., 'Positive finite prices and quantities')
    result = np.column_stack((np.log(after/before), np.log(now['forward']/now['spot']),
                              np.log(plan/before[:, 1])))
    require(result.shape == (8**j, len(FIELDS)) and np.isfinite(result).all(), 'Five finite log columns')
    return result


def _box(bid, limit):
    """Select the same strict faces as live_limits.project, without a distance cutoff.

    The unit in the bid can be small. Inferring the face from a submitted h
    alone loses the active side on a trial and at a zero-multiplier tie.
    """
    require(np.isfinite(bid).all(), 'Finite scaled position bids')
    centered = bid-bid.mean(1, keepdims=True)
    i = np.arange(len(bid))
    a = abs(centered).argmax(1)
    sign = np.where(centered[i, a] > 0., 1, -1)
    first = abs(centered[i, a]) > limit
    j, k = (a+1)%3, (a+2)%3
    diff = bid[i, j]-bid[i, k]
    second = first & (abs(diff) > limit)
    b = np.where(sign*diff > 0., k, j)
    selected = np.zeros(bid.shape, dtype=np.int8)
    selected[i, a] = sign*first
    selected[i, b] = -sign*second
    return selected


def _layer(t, state, control, z, child):
    m = t.m
    room = z['next_bonds'][:, :3]-np.asarray(m.p.debt_floors)
    collateral = z['bond_price']*z['next_bonds'][:, 3]-z['collateral']*z['spot']*abs(z['h'][:, 2])
    slots = np.r_[m.other, m.ded*m.mix]*m.c0.q
    require(np.isfinite(slots).all() and slots.min() > 0., 'Positive route capacity units')
    # live_cap.equations chooses the capacity slack at equality.
    capacity = z['space']/slots <= z['mult']/m.c0.spot
    flags = dict(flex=z['ds'] > m.c0.flexible, rush=z['hurry'] > 0.,
                 collateral=collateral <= 0., debt_W=room[:, 0] <= 0., debt_I=room[:, 1] <= 0.)
    flags.update(zip(CELLS, capacity.T, strict=True))
    if child is None:
        # #400/#413 boundary: no new dynamic portfolio, inventory and D
        # consumption are projected against their terminal policy targets.
        cash = state.copy()
        cash[:, 12:14] += (cash[:, 14:16]-t.h[:2])*(z['spot']-cash[:, 16])[:, None]
        goal = t.start(cash)
        flags.update(stock=z['inv']/m.qref < control[:, 17]-goal[:, 17],
                     debt_D=-room[:, 2]/m.c0.output > control[:, 9]-goal[:, 9])
        finite = (goal, room, collateral)
    else:
        n = len(state)
        future = {k: a.reshape(n, 8, *a.shape[1:]) for k, a in child.items()}
        # Obtain pre-projection Euler rows. Never compare raw price gaps
        # with tonnes or unscaled debt amounts.
        eq = m.conditions(state, z, future, True, t.prob).reshape(n, m.nu)
        flags.update(stock=z['inv']/m.qref < eq[:, 19], debt_D=room[:, 2]/m.c0.output < eq[:, 8])
        values = live_quota.values(m, z, child)
        bids = z['h']+(values-z['forward'][:, None])/t.unit
        flags.update(zip(('H_I', 'H_D', 'H_F'), _box(bids, t.volume).T, strict=True))
        finite = (eq, room, collateral)
    require(all(np.isfinite(a).all() for a in (*finite, z['h'], z['space'], z['mult'],
                z['hurry'], z['ds'], z['inv'])), 'Finite constraint margins')
    return {k: a.astype(np.int8, copy=False) for k, a in flags.items()}


def faces(t, x, v):
    """Return one discrete vector per constraint, in layer then address order.

    Dynamic vectors have 585 entries. Leaf vectors have 4096 and a leaf_
    prefix. Signed H indicators identify the active trading side. Binary
    collateral and W/I debt flags mark loss of strict feasibility. The latter
    three are diagnostics, since D is the only dynamic debt KKT in #607.
    """
    _layout(x, v, range(5))
    m = t.m
    units = np.asarray([m.qref, m.pref, m.c0.q, m.c0.spot, m.c0.output, t.unit, t.volume])
    require(t.mode == 'near' and t.closure == 'worker' and not t.extra
            and np.isfinite(units).all() and units.min() > 0.
            and np.array_equal(t.prob, np.full(8, .125)), 'D tree and positive equation units')
    layers = []
    z = t.allocation(x[0], v[0])
    for i in range(4):
        following = t.allocation(x[i+1], v[i+1])
        layers.append(_layer(t, x[i], v[i], z, following))
        z = following
    output = {k: np.concatenate([a[k] for a in layers]) for k in layers[0]}
    output.update({'leaf_'+k: a for k, a in _layer(t, x[4], v[4], z, None).items()})
    return output
