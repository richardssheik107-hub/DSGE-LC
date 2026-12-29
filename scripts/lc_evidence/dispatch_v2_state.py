"""#816. Checkpoint replay of a single signed, installed four-step D tree.

This checks event order within the model. The caller authenticates the root,
release dates, controls, terminal policy and equilibrium residuals separately.
"""
from itertools import product
from pathlib import Path

import numpy as np

from . import live_tree as _factory, live_timed_verify as timed
from .record import require


FILES = list(dict.fromkeys([*_factory.FILES, *timed.FILES, Path(__file__).resolve()]))
SIGNS = np.array(list(product((-1., 1.), repeat=4)))


def _peak(*terms):
    values = [float(np.max(np.abs(a))) for a in terms]
    require(np.isfinite(values).all(), 'Finite D state identities')
    return max(values)


def _positions(pair):
    return np.column_stack((pair, -pair.sum(axis=1)))


def _ledger(m, x, v, z):
    """Recover orders by vintage and price the invoice, not the gate flow."""
    a, l, e, r = m.loss, m.late, m.e, m.pickup_r
    p = m.p
    y = m.positive_anchor*np.exp(v[:, :24])
    q, j, c, wage, spot, forward, bond = y[:, :7].T
    prior, due = x[:, 5], x[:, 19]
    older = (due-(1.-l)*prior)/l
    nxt = (1.-l)*c+l*prior
    held, old = r*prior, r*older
    picked = (1.-l-r)*prior+(l+a*r)*older
    reserve, fresh = e*nxt/a, (1.-e)*due
    inv = y[:, 17]-m.qref
    ds = q+a*x[:, 18]-inv-reserve-fresh
    opening = x[:, 18]+e*due/a+old
    closing = inv+reserve+held
    own = np.column_stack((z['q_sc'], z['q_mica']))-z['toll'][:, None]*m.mix[:2]
    use = own/m.feed0
    receipts = 1.+z['raw_rho']/m.kR
    point = spot+m.tau*z['charge']
    advance = point-m.share*z['U']+p.storage_linear
    invoice = spot*ds+point*fresh+advance*reserve
    # Only the first three bond faces are independent. The financial
    # sector's face clears the market. Its budget is an equilibrium check.
    payment = x[:, 14:16]*(spot-x[:, 16])[:, None]
    expense = z['cq']+z['cj']+z['extra']+z['adjustment']+z['storage']
    bill = p.storage_linear*held+.5*m.flex_k*np.maximum(ds-m.c0.flexible, 0.)**2
    income = np.column_stack((
        wage*z['nw'],
        invoice-p.storage_linear*reserve-expense-wage*q/p.al+payment[:, 0],
        z['pb']*z['yb']-wage*z['nd']-invoice-z['ac']-bill+payment[:, 1]))
    budget = x[:, 11:14]+income-y[:, 7:10]-bond[:, None]*z['next_bonds'][:, :3]
    return dict(
        dated_controls=_peak(z['q']-q, z['j']-j, z['c']-c, z['planned']-y[:, 16],
                             z['spot']-spot, z['forward']-forward, z['inv']-inv,
                             np.column_stack([z['a_'+k] for k in ('sc','mica','salt')])-y[:, 19:22]),
        lots=_peak(z['due']-due, z['due_next']-nxt, z['held']-held, z['held_old']-old,
                   z['picked']-picked, z['ds']-ds, z['gate_out']-picked-ds),
        titles=_peak(z['earmarked']-(1.-m.tau)*reserve, z['client']-m.tau*reserve,
                     z['plant_stock']-closing, q+a*opening-z['gate_out']-closing),
        raw_material=_peak(z['raw_start']-x[:, 25:27], z['raw_buy']-receipts,
                           z['raw_use']-use, z['raw_end']-x[:, 25:27]-receipts+use),
        prices=_peak(z['point_price']-point, z['advance_price']-advance, z['dispatch_bill']-bill),
        securities=_peak(z['h']-_positions(v[:, 24:26]), z['next_bonds'].sum(axis=1), budget))


def _edge(t, x, z, saved):
    """Independent 16-way transition, comparing the original eight representatives."""
    m = t.m
    full = timed.transition(t, x, z)
    actual = m.successors(x, z)
    retained = t.move(x, z)
    require(actual.shape == full.shape == (len(x), 16, 27)
            and retained.shape == (len(x), 8, 27), 'Full and representative D transitions')
    child = saved.reshape(len(x), 8, 27)
    diff = child-full[:, 1::2]
    errors = {f'x{k:02d}': _peak(diff[:, :, k]) for k in range(27)}
    # All inherited quantities are set before observing any of the eight
    # innovations. News in x0 includes the new draw; x23 and x24 do not.
    older = (child[:, :, 19]-(1.-m.late)*child[:, :, 5])/m.late
    errors.update(
        restart=_peak(retained-child),
        full_transition=_peak(actual-full, retained-actual[:, 1::2]),
        predetermined=_peak(child[:, :, 4:]-child[:, :1, 4:]),
        plan=_peak(child[:, :, 17]-z['planned'][:, None]),
        cohort_carry=_peak(older-x[:, 5, None], m.pickup_r*older-z['held'][:, None]),
        news=_peak(child[:, :, 0]-child[:, :, 23]-m.now*m.primitive[0]*SIGNS[None, 1::2, 0]),
        inherited_h=_peak(_positions(saved[:, 14:16])-np.repeat(z['h'], 8, axis=0)),
        inherited_bonds=_peak(_positions(saved[:, 11:14])-np.repeat(z['next_bonds'], 8, axis=0)))
    return errors


def check(t, X, V):
    """Return absolute maxima. Each restart reads only its own checkpoint and controls."""
    m = t.m
    require(len(X) == len(V) == 5 and (t.ix, t.mode, t.closure, t.extra) == (1, 'near', 'worker', False)
            and (m.ns, t.nu, m.e, m.late, m.tau, m.loss, m.pickup_r, m.title_excluded)
            == (27, 32, .25, .25, .5, .99, .09375, 0.) and m.flex_k == m.u
            and np.array_equal(m.eps, SIGNS) and np.array_equal(m.prob, np.full(16, 1./16))
            and np.array_equal(t.prob, np.full(8, .125)), 'Signed D BOTH and original branch order')
    for i, (x, v) in enumerate(zip(X, V, strict=True)):
        for a, width in ((x, 27), (v, 32)):
            require(isinstance(a, np.ndarray) and a.shape == (8**i, width)
                    and a.dtype.kind == 'f' and np.isfinite(a).all(), 'Finite D layers in address order')
    peaks = {}
    running = X[0].copy()
    for i, (x, v) in enumerate(zip(X, V, strict=True)):
        state, control = x.copy(), v.copy()
        z = t.allocation(state, control)
        errors = _ledger(m, state, control, z)
        errors['uninterrupted'] = _peak(running-x)
        if i < 4:
            errors.update(_edge(t, state, z, X[i+1]))
            # Independent of the checkpoints after layer zero.
            running = t.move(running, t.allocation(running, v.copy())).reshape(-1, 27)
        for k, value in errors.items():
            peaks[k] = max(peaks.get(k, 0.), value)
    return peaks
