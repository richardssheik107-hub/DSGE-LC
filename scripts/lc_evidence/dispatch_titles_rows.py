"""#668. Fixed inventory definitions on matched D, S, A and A0 histories."""
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]
COLUMNS = ('physical', 'less_paid', 'less_paid_client', 'free')


def _real(a, shape):
    require(isinstance(a, np.ndarray) and a.shape == shape and a.dtype.kind in 'fiu'
            and np.isfinite(a).all(), 'Finite observations at all stored addresses')
    return a


def _same(*errors):
    require(all(np.isfinite(e).all() and np.max(np.abs(e)) <= 1.e-10 for e in errors),
            'Matched plant, custody and transition accounts')


def _layout(states, decisions, start, option=None):
    require(states is not None and decisions is not None
            and len(states) == len(decisions) == 5-start, 'Complete dated tree')
    for i, (s, v) in enumerate(zip(states, decisions, strict=True), start):
        _real(s, (8**i, 27+int(i-1 == option)))
        _real(v, (8**i, 32+int(i == option)))


def _ledger(m, s, z, move, carried, previous):
    """Keep paid pickup and both types of advance production disjoint."""
    n = len(s)
    for k in ('q', 'c', 'planned', 'inv', 'plant_stock', 'due', 'due_next', 'held',
              'held_old', 'client', 'earmarked', 'picked', 'ds', 'gate_out', 'batch_new',
              'unassigned', 'toll', 'own', 'q_sc', 'q_mica', 'q_salt'):
        _real(z[k], (n,))
    a, e, l, r = m.loss, m.e, m.late, m.pickup_r
    first, due = s[:, 5], s[:, 19]
    older = (due-(1.-l)*first)/l
    opening = s[:, 18]+e*due/a+r*older
    nxt = (1.-l)*z['c']+l*first
    reserve = e*nxt/a
    fresh = (1.-e)*due+carried-move
    batch = fresh+reserve
    picked = due+carried-move-r*first+a*r*older
    inv, plant = z['inv'], z['plant_stock']
    require(min(v.min() for v in (first, older, fresh, picked, reserve, z['q'], z['c'],
                                  z['ds'], opening, plant)) > 0.
            and min(inv.min(), s[:, 18].min(), move.min(), carried.min(),
                    ((1.-l)*(1.-e)*first-move).min()) >= -1.e-8,
            'Positive cohorts and valid free inventory or exercise quantities')
    _same(z['due']-due, z['due_next']-nxt, z['held']-r*first, z['held_old']-r*older,
          z['client']-m.tau*reserve, z['earmarked']-(1.-m.tau)*reserve,
          z['batch_new']-batch, z['unassigned']-z['q']+batch, z['toll']-m.tau*batch,
          z['q']-z['own']-z['toll'], z['q']-z['q_sc']-z['q_mica']-z['q_salt'],
          z['picked']-picked, z['gate_out']-z['ds']-picked,
          plant-inv-reserve-r*first, z['q']+a*opening-plant-z['gate_out'])
    for name, value in (('physical', inv+reserve),
                        ('physical_delivery', z['ds']+due+carried-move)):
        if name in z:
            _same(_real(z[name], (n,))-value)
    if previous is not None:
        def inherited(k):
            return np.repeat(previous[k], 8)
        _same(s[:, 4]-inherited('q'), first-inherited('c'), s[:, 17]-inherited('planned'),
              s[:, 18]-inherited('inv'), due-inherited('due_next'), opening-inherited('plant_stock'),
              z['held_old']-inherited('held'))
    # Reconstruct from components to preserve a zero free-stock face exactly.
    return np.column_stack((plant, inv+reserve, inv+z['earmarked'], inv))


def rows(t, x, v, j, problem=None, X=None, V=None, Z=None, W=None):
    """Return (parent, target) with 8**j rows in the original signed order.

    Each pair uses its own parent's Q. Supply D alone, the surprise suffix
    S, or the full announced tree A. A0 adds a revoked suffix starting at
    A's exact target state. The fourth column retains signed numerical
    roundoff and may be zero. This function does not take logarithms.
    """
    m = t.m
    require(type(j) is int and j in (1, 2) and m.e == m.late == .25
            and m.tau == .5 and m.pickup_r == .09375 and m.title_excluded == 0.
            and 0. < m.loss <= 1. and m.qref > 0.
            and np.array_equal(t.prob, np.full(8, .125)), 'Dated BOTH tree')
    _layout(x, v, 0)
    revoke = Z is not None or W is not None
    announced = problem is not None and hasattr(problem, 'j')
    require(not revoke or announced, 'Withdrawal requires the announcement history')
    if problem is None:
        require(X is None and V is None, 'Original arm has no replacement controls')
    else:
        require(problem.inner is t and problem.m is m, 'Common signed model')
        start = 0 if announced else j
        _layout(X, V, start, j)
        require((not announced or problem.j == j) and np.array_equal(problem.start, x[start])
                and np.array_equal(X[0], x[start]), 'Unchanged inherited state and target date')
    if revoke:
        _layout(Z, W, j)
        require(np.array_equal(Z[0], X[j]), 'Revocation inherits the entire announced target')

    # Recheck the prefix, target and first subsequent state. The last link
    # also verifies the physical quantity carried to the repayment date.
    option = problem is not None and not revoke
    shock = [0, 1, 2, 3, 23, 24]
    previous = expected = None
    result = []
    for i in range(j+2):
        if revoke and i >= j:
            s, u, allocate = Z[i-j], W[i-j], t.allocation
        elif announced or (problem is not None and i >= j):
            k = i if announced else i-j
            s, u, allocate = X[k], V[k], problem.allocation
        else:
            s, u, allocate = x[i], v[i], t.allocation
        if expected is not None:
            _same(expected-s[:, :27])
        _same(s[:, shock]-x[i][:, shock])
        z = allocate(s, u)
        move = carried = np.zeros(len(s))
        if option and i == j:
            move = u[:, 32]*m.qref
            if announced:
                move = np.clip(move, 0., (1.-m.e)*(1.-m.late)*s[:, 5])
        if option and i == j+1:
            carried = np.repeat(previous['defer'], 8)
            _same(s[:, 27]-carried)
        for name, value in (('defer', move), ('backlog', carried)):
            require(name in z or not (option and i >= j), 'Complete exercise and repayment ledger')
            if name in z:
                _same(_real(z[name], (len(s),))-value)
        levels = _ledger(m, s, z, move, carried, previous)
        if i == j-1:
            scale = np.repeat(z['q'], 8)[:, None]
            result.append(np.repeat(levels, 8, axis=0)/scale)
        if i == j:
            result.append(levels/scale)
        if i <= j:
            full = _real(m.successors(s, z), (len(s), 16, 27))
            expected = full[:, 1::2].reshape(-1, 27)
        previous = z
    return tuple(_real(a, (8**j, 4)) for a in result)
