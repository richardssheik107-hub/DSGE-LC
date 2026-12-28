"""#658. Marginal one-month postponement of a fresh first lot on a signed #607 tree.

The caller authenticates the four-step tree and installs the full 'both' arm.
All physical fields are levels. The experiment changes neither the solved tree
nor the earlier prepaid reserve. It screens a downstream price-taking incentive
and says nothing about the ability of either party to implement a new schedule.
"""
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]
TOL = 1.e-10
ROUTES = ('q_sc', 'q_mica', 'q_salt')
LEVELS = ('q', *ROUTES, 'c', 'ds', 'inv', 'plant_stock', 'due', 'due_next', 'picked',
          'held', 'held_old', 'gate_out', 'point_price', 'spot', 'planned', 'batch_new',
          'unassigned', 'client', 'earmarked')


def _real(a, shape):
    a = np.asarray(a)
    require(a.shape == shape and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
            'One finite real result per address')
    return a


def _check(*errors):
    require(all(np.isfinite(e).all() and np.max(abs(e)) <= TOL for e in errors),
            'Delivery dates, physical flows, cash prices and successor order')


def _layer(m, x, z):
    """Rebuild cohorts, manufacturing, invoices and physical flows at each address."""
    p, a, r = m.p, m.loss, m.pickup_r
    n = len(x)
    row = {key: _real(z[key], (n,)) for key in LEVELS}
    pb, yb, charge, flex = (_real(z[key], (n,)) for key in ('pb', 'yb', 'charge', 'flex_price'))
    cons = _real(z['consumption'], (n, 4))[:, 2]
    q0, c1, due = x[:, 4], x[:, 5], x[:, 19]
    c2 = (due-(1.-m.late)*c1)/m.late
    nxt = (1.-m.late)*row['c']+m.late*c1
    upper = (1.-m.e)*(1.-m.late)*c1
    fresh = (1.-m.e)*due
    reserve = m.e*nxt/a
    opening = x[:, 18]+m.e*due/a+r*c2
    picked = due-r*c1+a*r*c2
    require(min(np.min(v) for v in (q0, c1, c2, row['c'], picked-upper, cons, pb, yb, row['ds'],
                                     row['point_price'], *(row[k] for k in ROUTES))) > 0.,
            'Positive original cohorts, routes, receipts and consumption')
    point = row['spot']+m.tau*charge
    unit = p.alpha_c*pb*yb/picked
    _check(row['due']-due, row['due_next']-nxt, row['held']-r*c1, row['held_old']-r*c2,
           row['picked']-picked, row['gate_out']-row['ds']-picked,
           upper-.5625*c1, fresh-upper-(1.-m.e)*m.late*c2,
           row['client']-m.tau*reserve, row['earmarked']-(1.-m.tau)*reserve,
           row['batch_new']-fresh-reserve, row['q']-row['batch_new']-row['unassigned'],
           row['q']-sum(row[k] for k in ROUTES), row['plant_stock']-row['inv']-reserve-r*c1,
           row['q']+a*opening-row['gate_out']-row['plant_stock'],
           row['point_price']-point, flex-row['spot']-m.flex_k*np.maximum(row['ds']-m.c0.flexible, 0.),
           flex*row['ds']-p.alpha_s*pb*yb)
    row.update(q_prev=q0, c_prev=c1, c_prev2=c2, fresh=fresh, fresh_next=(1.-m.e)*nxt,
               upper=upper, unit=unit, now=unit-point, opening_stock=opening,
               stock_change=row['plant_stock']-opening, loss=(1.-a)*opening, flex_price=flex)
    return row, cons


def screen(t, X, V, j):
    """Return arrays of length 8**j. G < 0 favors deferral at the unaltered prices.

    The postponed unit is manufactured and paid for one month later. It is not
    a held unit, so it neither decays nor attracts another storage charge.
    """
    m, p = t.m, t.m.p
    require(type(j) is int and j in (0, 1, 2) and len(X) == len(V) == 5
            and all(x.shape == (8**i, 27) and v.shape == (8**i, 32)
                    for i, (x, v) in enumerate(zip(X, V, strict=True))),
            'Four-step #607 tree and one comparison layer')
    require(m.e == m.late == .25 and m.tau == .5 and m.pickup_r == .09375
            and m.flex_k == m.u > 0. and m.title_excluded == 0.
            and 0. < m.loss == p.inventory_survival <= 1. and min(p.beta, p.alpha_c, p.alpha_s) > 0.
            and np.array_equal(m.prob, np.full(16, 1./16)) and np.array_equal(t.prob, np.full(8, .125)),
            'Full both arm and original conditional probabilities')
    for i in range(j+1):
        n = 8**i
        x, v = _real(X[i], (n, 27)), _real(V[i], (n, 32))
        z = t.allocation(x, v)
        y = _real(m.successors(x, z), (n, 16, 27))
        stored = _real(X[i+1], (8*n, 27)).reshape(n, 8, 27)
        _check(y[:, 1::2]-stored, y[:, :, 4]-z['q'][:, None], y[:, :, 5]-z['c'][:, None],
               y[:, :, 18]-z['inv'][:, None], y[:, :, 19]-z['due_next'][:, None])
    row, cons = _layer(m, x, z)
    states = y.reshape(16*n, 27)
    policy = np.repeat(_real(V[j+1], (8*n, 32)), 2, axis=0)
    after, next_cons = _layer(m, states, t.allocation(states, policy))
    # Check both collateral successors, including those absent from the compressed tree.
    _check(*(a[::2]-a[1::2] for a in (*after.values(), next_cons)),
           after['opening_stock'].reshape(n, 16)-row['plant_stock'][:, None],
           after['held_old'].reshape(n, 16)-row['held'][:, None],
           after['fresh'].reshape(n, 16)-row['fresh_next'][:, None])
    future = after['now'].reshape(n, 16)
    discount = p.beta*(cons[:, None]/next_cons.reshape(n, 16))**p.gamma[2]
    discounted = (discount*future) @ m.prob
    _check(discounted-(discount[:, 1::2]*future[:, 1::2]) @ t.prob)
    row.update(discounted=discounted, g=row['now']-discounted)
    return {k: _real(a, (n,)).copy() for k, a in row.items()}
