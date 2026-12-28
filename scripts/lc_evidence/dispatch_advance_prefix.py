"""#664. Independent prefix for a known one-off right on a #607 tree.

Only the final prefix step prices the upper-bound rent of the next order.
The target is a handoff, not a terminal date. Its own decisions and suffix
are audited by the caller using the returned lower collateral history.
"""
from itertools import product
from pathlib import Path

import numpy as np

from . import dispatch_defer_edges as old, dispatch_advance_envelope as envelope
from .record import require


FILES = list(dict.fromkeys([*old.FILES, *envelope.FILES, Path(__file__).resolve()]))
screen, peak, combine = old.screen, old.peak, old.combine


def _layout(problem, X, V):
    t, j = problem.inner, problem.j
    m = t.m
    require(type(j) is int and j in (1, 2) and len(X) == len(V) == 5,
            'One target before the unchanged four-step endpoint')
    for i, (x, v) in enumerate(zip(X, V, strict=True)):
        old._real(x, (8**i, 27+int(i == j+1)))
        old._real(v, (8**i, 32+int(i == j)))
    old._real(problem.start, (1, 27))
    old._real(problem.lower, (1, 27))
    require(t.mode in ('near', 'free') and not t.extra and t.nu == 32 and t.lam == 1.
            and m.ns == t.ns == 27 and m.nu == 26 and m.npositive == 24
            and m.pickup_r == .09375 and m.e == m.late == .25 and m.flex_k == m.u
            and m.title_excluded == 0. and m.p.collateral_bar > 0.
            and 0. <= m.p.shock_persistence[3] < 1. and m.p.shock_scales[3] > 0.
            and np.array_equal(m.eps, np.array(list(product((-1., 1.), repeat=4))))
            and np.array_equal(m.prob, np.full(16, 1./16)) and np.array_equal(t.prob, np.full(8, .125)),
            'Full BOTH arm, original signs and probabilities')


def _last_equations(problem, x, z, future, f):
    """Direct 16-way revaluation, including the announced option in row 5."""
    t, n = problem.inner, len(x)
    m = t.m
    risk, credit = screen.risk, screen.credit
    compact = {k: a[1::2] for k, a in f.items()}
    full = {k: a.reshape(n, 16, *a.shape[1:]) for k, a in f.items()}
    values, wedge, discount = risk.pricing(m.p, z, f)
    eta, debt_raw, debt_scaled, complement = credit.debt(m, z, f)
    bond = z['bond_price'][:, None]-discount.sum(1)
    worker = m.p.beta*(z['consumption'][:, 0, None]/full['consumption'][:, :, 0])**m.p.gamma[0]
    errors = dict(dynamic_complement=complement,
                  bond_foc=peak(bond[:, [0, 2]], bond[:, 1]-eta, z['bond_price']-worker.mean(1)),
                  valuation=peak(values-risk.src.values(m, z, compact), values-risk.src.values(m, z, f)))
    if t.mode == 'near':
        prices, position = risk.intervals(z['h'], values, z['forward'], t.volume, t.unit)
        combine(errors, position)
    else:
        errors['free_futures'] = peak(wedge, values-z['forward'][:, None])
    delta, checks = credit.base.carry(t, x, z, future, f, wedge, discount)
    combine(errors, checks)
    stock_scaled, stock_raw = screen.stock.kkt(z['inv'], delta, m.qref, m.pref)
    space = z['space']/(np.r_[m.other, m.ded*m.mix]*m.c0.q)
    capacity = np.minimum(z['mult']/m.c0.spot, space)
    order, queue, checks = old._orders(m, x, z, full)
    combine(errors, checks)
    # risk.pricing uses I,D,F in that order and includes each branch's 1/16.
    rent = (1.-m.e)*(1.-m.late)*(discount[:, :, 1]*full['mu_upper']).sum(1)
    submitted = []
    for scaled, label in ((False, 'raw'), (True, 'scaled')):
        eq = m.conditions(x, z, full, scaled, m.prob).reshape(n, 26)
        scale = m.c0.spot if scaled else 1.
        eq[:, 5] -= rent/scale
        combine(errors, dict(dispatch_order=peak(eq[:, 5]-(order-rent)/scale),
                             dispatch_queue=peak(eq[:, 20]-queue/(m.pref if scaled else 1.))))
        errors['stock_derivative_'+label] = peak(eq[:, 19]-delta/(m.pref if scaled else 1.))
        errors['e35_'+label] = peak(eq[:, 8]-eta/(m.p.beta if scaled else 1.))
        eq[:, 8] = debt_scaled if scaled else debt_raw
        eq[:, 19] = stock_scaled if scaled else stock_raw
        if t.mode == 'near':
            eq[:, 10:13] = prices/np.array([m.c0.spot, m.c0.q, m.c0.q]) if scaled else prices
        rebuilt = np.column_stack((eq, capacity))
        actual = old._real(problem.equations(x, z, f, scaled, full=True), (n, 32))
        folded = old._real(problem.equations(x, z, compact, scaled, full=False), (n, 32))
        errors['twins_'+label] = peak(actual-folded)
        errors['fold_'+label] = peak(actual-rebuilt, folded-rebuilt)
        errors[label] = peak(actual, folded, rebuilt)
        submitted.append(actual)
    combine(errors, envelope.audit(t, x, z, f, *submitted))
    return errors


def _handoff(problem, x, z, saved, choices):
    t, n = problem.inner, len(x)
    m = t.m
    y = old._real(screen.timed.transition(t, x, z), (n, 16, 27))
    kept = y[:, 1::2]
    future = y.reshape(-1, 27)
    # Repeat each stored decision over its two current signs, then copy
    # the whole ordered kernel once per inherited collateral endpoint.
    policies = np.repeat(choices, 2, axis=0).reshape(-1, 16, 33)
    policy = np.repeat(policies, 2, axis=0).reshape(-1, 33)
    f = problem.allocation(future, policy)
    for key in ('option', 'xi', 'mu_upper', 'mu_lower', 'backlog', 'defer'):
        old._real(f[key], (16*n,))
    inherited = np.column_stack((future[:, 14:16], -future[:, 14:16].sum(1)))
    payoff = inherited*(f['spot']-future[:, 16])[:, None]
    delivered = f['spot'].reshape(n, 16)-z['forward'][:, None]
    errors = dict(
        transition=peak(y-old._real(m.successors(x, z), y.shape),
                        kept-old._real(problem.move(x, z), kept.shape),
                        kept[1::2].reshape(saved.shape)-saved,
                        f['option']-1., f['xi']-policy[:, 32], f['backlog'],
                        kept[:, :, 17]-z['planned'][:, None],
                        f['held_old'].reshape(n, 16)-z['held'][:, None]),
        pair=old._pair(m, future, f),
        transfer=peak(payoff.reshape(n, 16, 3)-z['h'][:, None, :]*delivered[:, :, None]),
        inherited=peak(y[:, :, 11:14]-z['next_bonds'][:, None, :3],
                       y[:, :, 14:16]-z['h'][:, None, :2], y[:, :, 16]-z['forward'][:, None]),
        stock_link=peak(y[:, :, 18]-z['inv'][:, None]),
        queue=peak(kept[1::2, :, [0, 23, 24]]-saved.reshape(-1, 8, 27)[:, :, [0, 23, 24]]),
        shock=peak((kept[:, :, 0]-kept[:, :, 23])/m.now-m.primitive[0]*m.eps[None, 1::2, 0],
                   screen.signed._innovation_error(m, x, kept)))
    combine(errors, _last_equations(problem, x, z, future, f))
    following = np.stack((y[::2, ::2], y[1::2, 1::2]), axis=2).reshape(-1, 27)
    return errors, following


def audit(problem, X, V):
    """Return maxima, strict minima, stored/signed counts and the low target state."""
    _layout(problem, X, V)
    t, j = problem.inner, problem.j
    p = t.m.p
    gap = np.zeros((1, 27))
    gap[:, 3] = 2.*p.shock_scales[3]
    maxima = dict(initial=peak(X[0]-problem.start, X[0]-problem.lower-gap))
    minima = {}
    layer = np.stack((problem.lower, X[0]), axis=1).reshape(2, 27)
    parents = 0
    for i in range(j):
        v = np.repeat(V[i], 2, axis=0)
        z = problem.allocation(layer, v)
        require('option' not in z, 'Only the designated target can exercise the right')
        errors, low = old._controls(t, layer, v, z)
        combine(maxima, errors)
        combine(minima, low, True)
        parents += len(V[i])
        if i+1 == j:
            errors, layer = _handoff(problem, layer, z, X[i+1], V[i+1])
        else:
            errors, layer = old._children(problem, layer, v, z, X[i+1], V[i+1])
        gap[:, 3] = p.shock_persistence[3]*gap[:, 3]+2.*p.shock_scales[3]
        combine(maxima, errors)
        combine(maxima, dict(transition=peak(layer[1::2]-layer[::2]-gap)))
    require(len(layer) == 2*8**j and parents == (8**j-1)//7, 'Complete signed prefix')
    counts = dict(roots=1, depth=j, parents=parents, signed_parents=2*parents,
                  edges=32*parents, leaves=8**j)
    return maxima, minima, counts, layer[::2].copy()
