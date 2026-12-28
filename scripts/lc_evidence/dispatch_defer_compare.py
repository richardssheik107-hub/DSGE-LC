"""#661. Compare a verified one-off deferral forest with its exact #607 parent."""
from pathlib import Path

import numpy as np

from . import dispatch_market605 as market
from .record import require


FILES = [*market.FILES, Path(__file__).resolve()]
FIELDS = tuple(('q q_sc q_mica q_salt own toll batch unassigned fresh reserve due picked flex '
                'gate stock free held client earmarked stock_change loss c planned defer backlog '
                'logspot logbasis').split())
KEYS = FIELDS + tuple('next_'+k for k in FIELDS)
TOL = 1.e-10


def _check(*errors):
    require(all(np.isfinite(v).all() and np.max(np.abs(v)) <= TOL for v in errors),
            'Same signed history, calendar and physical balances')


def _real(a, shape):
    require(isinstance(a, np.ndarray) and a.shape == shape and a.dtype.kind in 'fiu'
            and np.isfinite(a).all(), 'Finite original and deferred tree arrays')


def _extend(a):
    return np.repeat(a, 8)


def _account(m, previous, x, z, move, carried):
    """One balance per physical successor in original units, before averaging."""
    a, e, l, r = m.loss, m.e, m.late, m.pickup_r
    n = len(x)
    def prev(k):
        return _extend(previous[k])

    for k in ('q', 'q_sc', 'q_mica', 'q_salt', 'own', 'toll', 'batch_new', 'unassigned',
              'due', 'due_next', 'picked', 'ds', 'gate_out', 'plant_stock', 'inv', 'held',
              'held_old', 'client', 'earmarked', 'c', 'planned', 'spot', 'forward'):
        _real(z[k], (n,))
    c1, due, old = prev('c'), prev('due_next'), prev('plant_stock')
    fresh = (1.-e)*due+carried-move
    reserve = e*((1.-l)*z['c']+l*c1)/a
    batch = fresh+reserve
    require(min(v.min() for v in (z['spot'], z['forward'], z['q'], z['plant_stock'], z['picked'],
                                  z['ds'], fresh, reserve, old)) > 0.
            and min(move.min(), carried.min(), ((1.-l)*(1.-e)*c1-move).min()) >= -1.e-8,
            'Positive levels and original one-time quantity bounds')
    _check(x[:, 4]-prev('q'), x[:, 5]-c1, x[:, 17]-prev('planned'), x[:, 18]-prev('inv'),
           x[:, 19]-due, z['due']-due, z['due_next']-((1.-l)*z['c']+l*c1),
           z['q']-z['q_sc']-z['q_mica']-z['q_salt'], z['q']-z['own']-z['toll'],
           z['toll']-m.tau*batch, z['batch_new']-batch, z['q']-batch-z['unassigned'],
           z['client']-m.tau*reserve, z['earmarked']-(1.-m.tau)*reserve,
           z['held']-r*c1, z['held_old']-prev('held'),
           old-x[:, 18]-e*due/a-z['held_old'], z['plant_stock']-z['inv']-reserve-z['held'],
           z['picked']-(due+carried-move-r*c1+a*prev('held')),
           z['gate_out']-z['ds']-z['picked'], z['gate_out']-z['q']-a*old+z['plant_stock'])
    return dict(q=z['q'], q_sc=z['q_sc'], q_mica=z['q_mica'], q_salt=z['q_salt'],
                own=z['own'], toll=z['toll'], batch=batch, unassigned=z['unassigned'],
                fresh=fresh, reserve=reserve, due=due, picked=z['picked'], flex=z['ds'],
                gate=z['gate_out'], stock=z['plant_stock'], free=z['inv'], held=z['held'],
                client=z['client'], earmarked=z['earmarked'], stock_change=z['plant_stock']-old,
                loss=(1.-a)*old, c=z['c'], planned=z['planned'], defer=move, backlog=carried,
                logspot=np.log(z['spot']), logbasis=np.log(z['forward']/z['spot']))


def _delta(before, after, scale):
    require(tuple(before) == tuple(after) == FIELDS, 'Complete two-date field order')
    return {k: (after[k]-before[k])/(1. if k in ('logspot', 'logbasis') else scale) for k in FIELDS}


def paths(problem, x, v, j, X, V):
    """Return #608 target arrays and paired changes per original target address.

    Quantities at both horizons use the same original pre-target Q. The next_
    fields average the eight individual changes, including their log price
    differences. stock is the closing level, stock_change the within-month
    increment. original_stock_change is the original increment, outside KEYS.
    """
    t, m = problem.inner, problem.m
    require(type(j) is int and j in (1, 2) and len(x) == len(v) == 5 and len(X) == len(V) == 5-j
            and m is t.m and m.title_excluded == 0. and m.pickup_r == .09375 and m.tau == .5
            and m.e == m.late == .25 and 0. < m.loss <= 1.
            and np.array_equal(t.prob, np.full(8, .125)), 'Original BOTH support and horizon')
    for i in range(5):
        _real(x[i], (8**i, 27))
        _real(v[i], (8**i, 32))
    n = 8**j
    for i in range(5-j):
        _real(X[i], (n*8**i, 27+int(i == 1)))
        _real(V[i], (n*8**i, 32+int(i == 0)))
    require(np.array_equal(X[0], x[j]) and np.array_equal(problem.start, x[j]),
            'Identical inherited states before the surprise')
    parent, old, later = (t.allocation(x[i], v[i]) for i in (j-1, j, j+1))
    new, future = (problem.allocation(X[i], V[i]) for i in (0, 1))
    for state, z, child in ((x[j-1], parent, x[j]), (x[j], old, x[j+1]), (X[0], new, X[1])):
        expected = m.successors(state, z)[:, 1::2].reshape(-1, 27)
        _check(expected-child[:, :27])
    move = V[0][:, 32]*m.qref
    carried = _extend(move)
    _check(x[j+1][:, :4]-X[1][:, :4], new['defer']-move, new['backlog'],
           carried-X[1][:, 27], future['backlog']-carried, future['defer'])
    scale = _extend(parent['q'])
    require(scale.shape == (n,) and np.isfinite(scale).all() and scale.min() > 0., 'Original Q')
    zero, zeros = np.zeros(n), np.zeros(8*n)
    original = _account(m, parent, x[j], old, zero, zero)
    revised = _account(m, parent, X[0], new, move, zero)
    now = _delta(original, revised, scale)
    next_old = _account(m, old, x[j+1], later, zeros, zeros)
    next_new = _account(m, new, X[1], future, zeros, carried)
    following = _delta(next_old, next_new, _extend(scale))

    # At the surprise the paid lot is fixed. Only free stock and new advance
    # production can change closing stock. Next month, today's order also
    # changes the delayed pickup and the second installment of the next batch.
    a, e, l, r = m.loss, m.e, m.late, m.pickup_r
    dc, ds = _extend(now['c']), _extend(now['stock'])
    _check(now['stock']-now['free']-e/a*(1.-l)*now['c'], now['held'], now['due'],
           now['picked']+now['defer'], now['gate']-now['q']+now['stock'],
           following['backlog']-_extend(now['defer']),
           following['picked']-following['backlog']-(1.-l-r)*dc,
           following['stock']-following['free']-e/a*((1.-l)*following['c']+l*dc)-r*dc,
           following['gate']-following['q']-a*ds+following['stock'])

    def target(z):
        levels = {i: market.levels(w, market.model.observed(m, w)) for i, w in ((j-1, parent), (j, z))}
        result, = market.market.transitions(levels, j, 1)
        _real(result, (n, 4))
        return result

    before, after = target(old), target(new)
    _check(after[:, 0]-before[:, 0]-now['logspot'], after[:, 3]-before[:, 3]-now['logbasis'])
    table = dict(now)
    table.update({'next_'+k: val.reshape(n, 8).mean(1) for k, val in following.items()})
    table['original_stock_change'] = original['stock_change']/scale
    for val in table.values():
        _real(val, (n,))
    return before, after, table
