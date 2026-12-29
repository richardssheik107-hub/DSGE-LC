"""Effective hours H. Local change to D with identical orders and dated innovations.

A slot has original activated monthly size C. Lost time h<1 leaves the
constant and linear components of the bill intact, but fewer running hours
must process the same quantity. Keep ore units and installed shares fixed.
"""
from pathlib import Path

import numpy as np

from .record import require

ROUTES = ('sc', 'mica', 'salt')
SOURCE = Path(__file__).resolve()


def technology(m, z, h):
    """Apply to a fresh D allocation exactly once. h is (rows,3), never inferred from y."""
    h = np.asarray(h)
    require(h.shape == (len(z['q']), 3) and np.isfinite(h).all() and np.all(h.real > 0)
            and 'hours' not in z, 'Three positive running fractions per row, one application')
    a = np.column_stack([z['a_'+k] for k in ROUTES])
    C = a*m.other
    dedicated = m.ded*m.mix
    F = a*dedicated
    toll = z['toll'][:, None]*m.mix
    require((C.real > 0).all() and (F.real > 0).all(), 'Original activation positive')
    dual, phi = np.split(z['mult'], 2, axis=1)
    wedge = dual.copy()
    wedge[:, :2] += z['raw_rho']
    b = m.slopes
    r0 = m.c0.q/m.A
    mu = m.p.alpha_q*r0**m.b
    bt = mu*m.b/r0
    own0 = C*z['raw_rate']
    w = C*h/b
    # Change of the common shadow-inclusive MC. The slot intercepts cancel.
    dmc = ((1.-h)*own0).sum(1)/w.sum(1)
    own = h*own0+w*dmc[:, None]
    rate = own/C
    # True variable costs including substitution, before inventory costs.
    own_cost = (own-own0)*(mu-b*r0)+.5*b*(own*rate/h-own0*z['raw_rate'])
    toll_cost = .5*bt*toll**2/F*(1/h-1)
    use = own[:, :2]/m.feed0
    end = z['raw_start']+z['raw_buy']-use
    raw_cost = .5*((m.kR*(z['raw_buy']-1)**2+m.kB*end**2)*m.feed0).sum(1)
    bill = (own_cost+toll_cost).sum(1)+raw_cost-z['raw_cost']
    marginal = bt*toll/F*(1/h-1)
    change = marginal@m.mix-dmc
    transfer = change*z['toll']
    bond = z['bond_price']
    z['next_bonds'][:, 1] += (transfer-bill)/bond
    z['next_bonds'][:, 2] -= transfer/bond
    z['next_bonds'][:, 3] += bill/bond
    z['raw_bond_sum'] -= bill/bond
    for k in ('line_expense', 'cq', 'dispatch_cost'):
        z[k] += bill
    for k in ('delta_MC', 'dispatch_mc'):
        z[k] += dmc
    for k in ('seg_fee', 'charge', 'fee'):
        z[k] += change
    for k in ('point_price', 'advance_price'):
        z[k] += m.tau*change
    # Envelope at fixed tonnes. Capacity rents use the same h as feasibility.
    rent = m.usable*(1-h)*(m.other*dual+dedicated*phi)
    activation = (.5*m.other*b*(z['raw_rate']**2-rate**2/h)
                  +.5*dedicated*bt*(toll/F)**2*(1-1/h)+rent)/m.shares
    for i,k in enumerate(ROUTES):
        z['q_'+k] = own[:, i]+toll[:, i]
        z['feed_'+k] = m.usable*h[:, i]*(C[:, i]+F[:, i])
        z['entry_'+k] += activation[:, i]
    z['activation'] = z['entry_sc']
    weighted = (w*wedge).sum(1)/w.sum(1)
    shift = .5*(w*(weighted[:, None]-wedge)**2).sum(1)
    slack = np.column_stack([m.usable*h*C-own, m.usable*h*F-toll])
    z.update(hours=h, raw_use=use, raw_end=end, raw_cost=raw_cost, raw_dispatch=shift,
             raw_raise=weighted, raw_rate=rate, space=slack)
    return z


def exposure(loss, persistence):
    """One notice per existing child, common recovery. No change at root or terminal."""
    d = np.asarray(loss, dtype=float)
    require(d.shape == (8,) and np.isfinite(d).all() and min(d) >= 0
            and max(d) < 1 and 0 <= persistence <= 1, 'Nonnegative bounded loss')
    return np.stack([d, persistence*d, persistence**2*d])


def at(schedule, j, line=0):
    require(schedule.shape == (3, 8) and j in (0, 1, 2, 3, 4)
            and line in (0, 1, 2), 'Three dated dynamic layers')
    h = np.ones((8**j, 3), dtype=np.result_type(float, schedule))
    if 1 <= j <= 3:
        h[:, line] -= np.repeat(schedule[j-1], 8**(j-1))
    return h
