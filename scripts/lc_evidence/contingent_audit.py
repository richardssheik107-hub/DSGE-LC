"""Check temporary within-route shifts and early regular deliveries from physical levels.

The six nominal cost cells, ore accounts, labor and financial contracts are
unchanged. Reuse their level checks, then add the derivatives of temporary
operation and replace the rush branch. Neither the dispatch solver nor any
policy coefficients enter this module.
"""
from pathlib import Path

import numpy as np

from . import feed_audit as fa
from .record import require


FILES = [*fa.FILES, Path(__file__).resolve()]
FIELDS = ('temporary', 'wedge', 'availability', 'window', 'rush_gap', 'standby_cost')


def detail(m, x, z):
    """Same interface as feed_audit.detail. Missing scenario fields mean a G6 continuation."""
    n, p = len(x), m.p
    present = [k in z for k in FIELDS]
    require(all(present) or not any(present), 'Incomplete contingent fields')
    scenario = all(present)
    if scenario:
        for k in FIELDS:
            shape = (n, 3) if k in FIELDS[:3] else (n,)
            require(z[k].shape == shape and np.isfinite(z[k]).all(), 'Invalid '+k)
        u, window = z['availability'], z['window']
    else:
        u, window = np.full((n, 3), m.usable), np.zeros(n)
    require(np.all((u > 0.) & (u <= m.usable)) and np.all(window >= 0.), 'Invalid capacity or window')
    book = fa.detail(m, x, z)
    err = book['errors']
    Q, T, P, C, I = (z[k] for k in ('q', 'toll', 'spot', 'c', 'inv'))
    K = x[:, 6]+x[:, 9:11]@p.ramp_weights
    a = np.column_stack([z['a_'+k] for k in fa.ROUTES])
    q = np.column_stack([z['q_'+k] for k in fa.ROUTES])
    toll = np.column_stack([z['toll_'+k] for k in fa.ROUTES])
    own = q-toll
    s = m.shares
    b = np.maximum(q/(s*u)-a, 0.)
    fee = .5*m.chi*(b**2@s)/K
    wedge = m.chi*b/(K[:, None]*u)
    # Differentiate at fixed physical tonnes. The marginal expansion benefit
    # is divided by the line share in the normalised activation conditions.
    entry_delta = -m.chi*b/K[:, None]
    rent_delta = fee/K
    unit_delta = wedge[:, 2]  # old audit uses the brine cell as the reference
    seg_delta = wedge@m.mix-unit_delta
    capacity = (a+b)*u*s
    if scenario:
        err['standby_cost'] = z['standby_cost']-fee
    else:
        # A legacy policy cannot silently exercise a missing recourse choice.
        err['unrecorded_standby'] = b.max(1)
    for j, k in enumerate(fa.ROUTES):
        err['capacity_'+k] = z['feed_'+k]-capacity[:, j]
        err['marginal_'+k] += wedge[:, j]-unit_delta
        err['entry_'+k] -= entry_delta[:, j]
        if scenario:
            err['temporary_'+k] = z['temporary'][:, j]-b[:, j]
            err['wedge_'+k] = z['wedge'][:, j]-wedge[:, j]

    old_inv = p.inventory_survival*x[:, 18]
    early = m.e*((1-m.late)*C+m.late*x[:, 5])/p.inventory_survival
    fresh = (1-m.e)*x[:, 19]
    flow = Q+old_inv-I-early
    priority = m.share*flow
    gap = priority-old_inv-window
    used = np.minimum(np.maximum(priority-old_inv, 0.), window)
    rush = np.maximum(gap, 0.)
    U = m.u*rush
    if scenario:
        err['rush_gap'] = z['rush_gap']-gap
    err['priority_balance'] = priority-np.minimum(old_inv, priority)-used-rush
    err['ledger_hurry'] = z['hurry']-rush
    err['ledger_U'] = z['U']-U
    dU = U-book['U']
    d_extra = .5*m.u*(rush**2-np.maximum(priority-old_inv, 0.)**2)
    d_point = m.tau*seg_delta
    d_pre = d_point-m.share*dU
    # fa.detail already values the actual six volumes, their nominal hours
    # and both ore accounts. Add only the missing real expense and transfers.
    increments = dict(activation=entry_delta[:, 0], seg_fee=seg_delta, charge=seg_delta,
                      fee=seg_delta, point_price=d_point, advance_price=d_pre,
                      raw_raise=unit_delta, extra=d_extra, cq=fee, line_expense=fee,
                      dispatch_cost=fee, delta_MC=unit_delta, dispatch_mc=unit_delta,
                      delta_rent=rent_delta, dispatch_rent=rent_delta)
    for k, delta in increments.items():
        err['ledger_'+k] -= delta
    spending = fee+d_extra
    transfer = T*seg_delta-early*m.share*dU
    err['E33.budget_I'] += spending-transfer
    err['E33.budget_D'] += transfer
    err['bond_ledger'] += spending
    err['E38.final_resources_redundant_audit'] -= spending
    # Cross-check the actual prices against the invoice independently of
    # the difference calculation. Customer material is supplied only once.
    billed = (P*z['ds']+(P*(1-m.tau)+m.tau*(z['fee']+.5*z['m']))*(fresh+early)
              +early*(p.storage_linear-m.share*U))
    err['actual_invoice'] = billed-P*z['ds']-fresh*z['point_price']-early*z['advance_price']

    # The window is an upper bound, not a shipment. Urgent tonnes must be
    # own physical output after advance production and today's client batch.
    regular = (1-m.share)*flow-m.tau*fresh
    available = Q-early-m.tau*fresh
    err['window_source'] = np.maximum(used-available, 0.)
    err['priority_source'] = np.maximum(used+rush-available, 0.)
    room = K[:, None]-a-b
    floor = np.minimum.reduce([
        regular, available-used-rush, fresh, early, m.tau*early, (1-m.tau)*early,
        T, fresh+early-T, Q-fresh-early, z['fee']-m.share*U, P-m.share*U,
        I, z['planned'], z['ds'], z['j'], C, own.min(1), toll.min(1), room.min(1),
        (p.m_bar+p.m_bar*np.expm1(x[:, 1, None])*m.expo).min(1),
        z['consumption'].min(1), (z['next_bonds'][:, :3]-p.debt_floors).min(1),
        z['next_bonds'][:, 3]*z['bond_price']-z['collateral']*P*abs(z['h'][:, 2]),
        z['raw_buy'].min(1), book['use'].min(1)])
    if m.storage:
        floor = np.minimum(floor, 1.+np.minimum(x[:, 25:], book['end']).min(1))
    static = np.maximum.reduce([abs(v) for k, v in err.items() if not k.startswith(('E33.', 'E38.'))])
    peak = np.maximum.reduce([abs(v) for v in err.values()])
    require(np.isfinite(peak).all() and np.isfinite(floor).all(), 'Nonfinite contingent ledger')
    book.update(error=static, peak=peak, floor=floor, U=U, entry=book['entry']+entry_delta,
                rent=book['rent']+rent_delta, net_mc=book['net_mc']+unit_delta,
                gain=book['gain']-(1-m.e)*d_point, prepaid=book['prepaid']+m.e/p.inventory_survival*d_pre,
                temporary=b, wedge=wedge, standby_cost=fee, rush_gap=gap, window_used=used,
                idle=room, priority_output=available, regular=regular)
    return book


def audit(m, x, z, y, f):
    """Check all 16 successors, using their own realized availability and windows."""
    fa.check_model(m)
    x = np.atleast_2d(x)
    flat = y.reshape(-1, m.ns)
    return list(fa.branches(m, x, z, y, f, detail(m, x, z), detail(m, flat, f)))
