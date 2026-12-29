"""#815. Static accounts with predetermined own spodumene arrivals.

The #606 physical and financial ledger receives the actual arrival levels.
Shadow charges enter the route optimum separately. Only controls() calls
allocation. The next posting is checked by the intertemporal audit.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import dispatch_accounts as old
from .record import ROOT, require

FILES = list(dict.fromkeys([*old.FILES, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_arrival_accounts.py']))
credit, peak, capacity = old.credit, old.peak, old.capacity
ROUTES = old.book.ROUTES
CHECKS = {
    'arrival_quantity': ('arrival_level_sc', 'arrival_level_mica'),
    'arrival_shadow': ('arrival_foc_sc', 'arrival_foc_mica', 'ledger_raw_raise', 'raw_cost_equal',
                       'marginal_sc', 'marginal_mica', 'marginal_salt'),
    'arrival_balance': tuple(field+'_'+k for k in ROUTES[:2]
                             for field in ('opening', 'use', 'reserve', 'material_balance')),
    'arrival_cost': ('ledger_raw_cost', 'ledger_line_expense', 'ledger_dispatch_cost', 'ledger_cq'),
    'arrival_cash': ('bond_ledger', 'bonds_zero', 'E38.final_resources_redundant_audit',
                     *('E33.budget_'+k for k in 'WIDF')),
}


def _layout(t, x, v):
    core = t.inner
    require(t.m is core.m and not core.extra and core.mode in ('near', 'free')
            and (core.ns, core.nu, t.m.npositive) == (27, 32, 24)
            and len(x) > 0 and x.ndim == v.ndim == 2 and len(x) == len(v)
            and x.shape[1] in (27, 28) and v.shape[1] in (32, 33)
            and all(np.isrealobj(u) and np.isfinite(u).all() for u in (x, v)),
            'Real levels and controls on a native or posted layer')
    return core


def detail(t, x, v, z):
    """Reconstruct the physical accounts and the augmented route FOCs independently."""
    core = _layout(t, x, v)
    m = core.m
    for field in ('raw_buy', 'raw_rho', 'raw_end', 'raw_start', 'raw_use'):
        a = np.asarray(z[field])
        require(a.shape == (len(x), 2) and np.isrealobj(a) and np.isfinite(a).all(),
                'Two real ore columns for '+field)
    require(np.array_equal(m.positive_anchor[22:24], np.ones(2)), 'Unit arrival controls')
    # v22 prices current own use even with predetermined receipts. It has
    # no physical floor on a posted layer. Mica retains its original rule.
    buy = np.empty((len(x), 2))
    buy[:, 0] = x[:, 27] if x.shape[1] == 28 else 1.+v[:, 22]
    buy[:, 1] = 1.+v[:, 23]
    rho = m.kR*v[:, 22:24]
    # #606 recalculates self-operated use (net of toll), end stocks, fees,
    # all production bills, E33 and E38. The actual quantities also define
    # the arrival and 1+end strict margins. Replace its old shadow rows below.
    ledger = old.detail(core, x[:, :27], dict(z, raw_buy=buy))
    errors = dict(ledger['errors'])
    margins = dict(ledger['margins'])
    for j, k in enumerate(ROUTES[:2]):
        errors['arrival_level_'+k] = z['raw_buy'][:, j]-buy[:, j]
        errors['arrival_foc_'+k] = z['raw_rho'][:, j]-rho[:, j]
        errors['material_balance_'+k] = (z['raw_start'][:, j]+z['raw_buy'][:, j]
                                         -z['raw_use'][:, j]-z['raw_end'][:, j])
        margins['arrival_'+k] = np.minimum(buy[:, j], z['raw_buy'][:, j])
        margins['new_feed_'+k] = np.minimum(margins['new_feed_'+k], 1.+z['raw_end'][:, j])

    slots = np.column_stack([z['a_'+k] for k in ROUTES])*m.other
    own = np.column_stack([z['q_'+k]-z['toll_'+k] for k in ROUTES])
    dual = v[:, 26:29]*m.c0.spot
    wedge = dual.copy()
    wedge[:, :2] += rho
    weights = slots/m.slopes
    mean = (weights*wedge).sum(1)/weights.sum(1)
    rate = m.c0.q/m.A
    # Common material and intercept terms cancel when differencing unit costs.
    cost = m.slopes*(own/slots-rate)+wedge
    unrestricted = (z['q']-z['toll']-rate*slots.sum(1))/weights.sum(1)
    errors['ledger_raw_raise'] = z['raw_raise']-mean
    errors['raw_cost_equal'] = cost[:, 2]-unrestricted-mean
    for j, k in enumerate(ROUTES):
        errors['marginal_'+k] = cost[:, j]-cost[:, 2]
    acc = np.maximum.reduce([np.abs(a) for a in errors.values()])
    floor = np.minimum.reduce(list(margins.values()))
    require(np.isfinite(acc).all() and np.isfinite(floor).all(), 'Finite physical and dual accounts')
    return dict(ledger, errors=errors, margins=margins, acc=acc, floor=floor)


def controls(t, x, v):
    """Return #606 allocation, errors, strict minima, settlement, margin and signed urgency."""
    core = _layout(t, x, v)
    m, state = core.m, x[:, :27]
    z = t.allocation(x, v)
    ledger = detail(t, x, v, z)
    strict = dict(ledger['margins'])
    signed, inv, room = (strict.pop(k) for k in ('urgency', 'inv', 'debt_D'))
    limit = capacity(m, state, z)
    context = core if core.mode == 'near' else SimpleNamespace(m=m, extra=False, volume=np.inf)
    charges = old._terms(m, state, z)[-1]
    errors, margin, wealth, pay = credit.risk.cash(context, state, dict(z, ac=z['ac']+charges))
    h = np.column_stack([v[:, 24:26], -v[:, 24:26].sum(1)])
    if core.mode == 'near':
        errors['volume'] = peak(np.maximum(abs(h)-core.volume, 0.))
    else:
        del errors['old_limit']
    rush = z['hurry']
    early = m.e*((1.-m.late)*z['c']+m.late*state[:, 5])/m.p.inventory_survival
    errors.update(
        debt_floor=peak(np.minimum(room, 0.), room-credit.slack(m, z)),
        debt_inherited=peak(np.minimum(state[:, 11:14]-np.asarray(m.p.debt_floors), 0.)),
        credit_cash=peak(limit-z['consumption'][:, 2]-z['bond_price']*room),
        ledger=peak(ledger['acc']), position_columns=peak(z['h']-h),
        capacity=peak(np.minimum(z['space'], z['mult']), z['space']*z['mult'],
                      z['mult']-v[:, 26:32]*m.c0.spot),
        gross=peak(inv+m.qref-m.positive_anchor[17]*np.exp(v[:, 17])),
        protected=peak(z['physical']-inv-early, z['client']+z['earmarked']-early),
        urgency=peak(signed-credit.base.urgency(m, state, z)),
        rush=peak(rush-np.maximum(signed, 0.), np.minimum(rush, rush-signed),
                  rush*(rush-signed), z['U']-m.u*rush),
        no_charge=peak(np.where(signed <= 0., rush, 0.), np.where(signed <= 0., z['U'], 0.)),
        shadow_control=peak(z['shadow_due']+m.pref-m.positive_anchor[18]*np.exp(v[:, 18])))
    for name, keys in CHECKS.items():
        errors[name] = peak(*(ledger['errors'][k] for k in keys))
    low = dict(collateral=float(margin.min()), wealth=float(wealth.min()),
               strict=float(np.minimum.reduce(list(strict.values())).min()),
               consumption_cap=float(limit.min()),
               dispatch_strict=float(np.minimum.reduce(list(ledger['dispatch_margins'].values())).min()))
    return z, errors, low, pay, margin, signed
