"""#682. Signed free-stock accounts from the target through the actual terminal layer."""
from itertools import product
from pathlib import Path

import numpy as np

from . import dispatch_spot_states as spot
from .record import require


FILES = [*spot.FILES, Path(__file__).resolve()]
FIELDS = ('spot', 'q', 'inv', 'U', 'batch_new', 'client', 'earmarked', 'ds', 'producer', 'prior')
SIGNS = np.array(list(product((-1., 1.), repeat=4)))
titles = spot.titles


def _account(m, state, control, z, choice, previous=None):
    n = len(state)
    u = b = np.zeros(n)
    if choice:
        u = control[:, 32]*m.qref
        if choice == 'A':
            u = np.clip(u, 0., (1.-m.late)*(1.-m.e)*state[:, 5])
    if state.shape[1] == 28:
        b = state[:, 27]
    for name, value in (('defer', u), ('backlog', b)):
        require(name in z or (not choice and state.shape[1] == 27), 'Explicit exercise and repayment')
        if name in z:
            titles._same(titles._real(z[name], (n,))-value)
    titles._ledger(m, state, z, u, b, previous)
    producer = titles._real(z['consumption'], (n, 4))[:, 1]
    prior = state[:, 18]
    values = dict(z, producer=producer, prior=prior)
    row = {k: titles._real(values[k], (n,)).copy() for k in FIELDS}
    require(producer.min() > 0. and row['spot'].min() > 0. and row['U'].min() >= 0.,
            'Positive producer consumption and price, nonnegative urgency cost')
    # The unmade lot returns whole. Advance production is never dispatched
    # twice and is excluded from the sales subject to the urgency charge.
    fresh = (1.-m.e)*state[:, 19]+b-u
    reserve = row['client']+row['earmarked']
    hurry = np.maximum(m.share*(row['ds']+fresh)-m.loss*prior, 0.)
    titles._same(row['batch_new']-reserve-fresh,
                 row['q']+m.loss*prior-row['inv']-row['ds']-row['batch_new'],
                 row['U']-m.u*hurry,
                 row['U']-m.u*np.maximum(m.share*(row['q']-reserve-row['inv'])
                                         -m.loss*(1.-m.share)*prior, 0.))
    if 'hurry' in z:
        titles._same(titles._real(z['hurry'], (n,))-hurry)
    return row


def _edge(m, previous, state, control, allocate, choice, saved):
    """Re-evaluate both collateral innovations at each retained physical policy."""
    x, z = previous
    n = len(x)
    y = titles._real(m.successors(x[:, :27], z), (n, 16, 27))
    # Adjacent signs differ only in collateral. Do not construct the negative
    # sign by repeating the positive state or the already measured responses.
    gap = y[:, 1::2]-y[:, ::2]
    titles._same(gap[:, :, :3], gap[:, :, 4:], gap[:, :, 3]-2.*m.p.shock_scales[3],
                 y[:, :, 18]-z['inv'][:, None])
    require((gap[:, :, 3] > 0.).all(), 'Distinct native collateral innovations')
    if state.shape[1] == 28:
        backlog = np.broadcast_to(z['defer'][:, None, None], (n, 16, 1))
        y = np.concatenate((y, backlog), axis=2)
    titles._same(y[:, 1::2].reshape(state.shape)-state)
    expanded = y.reshape(16*n, -1)
    policy = np.repeat(control, 2, axis=0)
    actual = _account(m, expanded, policy, allocate(expanded, policy), choice)
    for k in FIELDS:
        titles._same(actual[k][::2]-actual[k][1::2], actual[k][1::2]-saved[k])


def _walk(m, j, reference, states, decisions, prefix, suffix, option):
    previous = None
    rows = []
    for i, (s, v) in enumerate(zip(states, decisions, strict=True)):
        allocate = prefix if i < j else suffix
        choice = option if i == j else None
        titles._same(s[:, :4]-reference[i][:, :4], s[:, 23:25]-reference[i][:, 23:25])
        z = allocate(s, v)
        row = _account(m, s, v, z, choice, previous[1] if previous else None)
        if previous is not None:
            _edge(m, previous, s, v, allocate, choice, row)
        if i >= j:
            rows.append(row)
        previous = s, z
    return rows


def levels(t, x, v, j, prob, X, V, U, W, Z, Y):
    """Return one vector dictionary per date j..4 in retained parent-major order.

    The final row comes from the signed leaf controls. It supplies an endpoint
    and has no onward transition or inventory Euler condition in this audit.
    """
    m = t.m
    require(type(j) is int and j in (1, 2) and prob.j == j and prob.inner is t and prob.m is m
            and m.e == m.late == .25 and m.tau == .5 and m.pickup_r == .09375
            and m.title_excluded == 0. and m.qref > 0. and 0. < m.loss == m.p.inventory_survival <= 1.
            and 0. < m.share <= 1. and m.u > 0. and m.p.shock_scales[3] > 0.
            and np.array_equal(m.eps, SIGNS) and np.array_equal(m.prob, np.full(16, 1./16))
            and np.array_equal(t.prob, np.full(8, .125)), 'Original BOTH support and carry accounts')
    titles._layout(x, v, 0)
    titles._layout(X, V, 0, j)
    titles._layout(U, W, j, j)
    titles._layout(Z, Y, j)
    require(np.array_equal(prob.start, x[0]) and np.array_equal(X[0], x[0])
            and np.array_equal(U[0], x[j]) and np.array_equal(Z[0], X[j]),
            'Original and announced openings with all inherited target coordinates')
    forest = spot.surprise.Forest(t, x, v, j)
    base, advance = t.allocation, prob.allocation
    return dict(D=_walk(m, j, x, x, v, base, base, None),
                S=_walk(m, j, x, [*x[:j], *U], [*v[:j], *W], base, forest.allocation, 'S'),
                A=_walk(m, j, x, X, V, advance, advance, 'A'),
                A0=_walk(m, j, x, [*X[:j], *Z], [*V[:j], *Y], advance, base, None))
