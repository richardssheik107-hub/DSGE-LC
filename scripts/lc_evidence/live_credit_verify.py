"""#413. Independent checks for an E35 downstream debt floor on #411 rolling trees.

Use the same cash, inventory, plant, settlement, collateral and price tests as
#397. Only the D credit margin can bind. Reopen both collateral signs even
when re-evaluating a single parent with freshly re-planned children.
"""
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import live_opening_verify as base
from .record import require

risk, stock, peak = base.risk, base.stock, base.peak
T, threshold, combine = base.T, base.threshold, base.combine
FILES = list(dict.fromkeys([*base.FILES, Path(__file__).resolve()]))


def slack(m, z):
    return z['next_bonds'][:, 2]-m.p.debt_floors[2]


def capacity(m, x, z):
    """Maximum D consumption rebuilt from income, bills and the old position, never new borrowing."""
    quantity = (1.-m.late)*z['c']+m.late*x[:, 5]
    purchased = z['spot']*z['ds']+(1.-m.e)*x[:, 19]*z['point_price']
    purchased += z['advance_price']*m.e*quantity/m.p.inventory_survival
    settlement = x[:, 15]*(z['spot']-x[:, 16])
    cash = x[:, 13]+settlement+z['pb']*z['yb']-z['nd']*z['w']-z['ac']-purchased
    return cash-z['bond_price']*m.p.debt_floors[2]


def debt(m, z, f):
    """Implicit D multiplier in price units from the original 16-state conditional kernel."""
    c = z['consumption'][:, 2, None]
    later = f['consumption'][:, 2].reshape(len(c), 16)
    em = m.p.beta*((c/later)**m.p.gamma[2]).mean(1)
    eta = z['bond_price']-em
    room = slack(m, z)
    scaled, raw = stock.kkt(room, eta, m.c0.output, m.p.beta)
    return eta, raw, scaled, stock.validity(room, eta)


def terminal(m, z, desired, limit):
    """A binding upper bound on D consumption allows a shortfall, never an excess."""
    c = z['consumption'][:, 2]
    target = m.positive_anchor[9]*np.exp(desired)
    gap = desired-np.log(c/m.positive_anchor[9])
    room = slack(m, z)
    residual = -np.minimum(gap, room/m.c0.output)
    return residual, dict(leaf_complement=stock.validity(room, gap),
                          leaf_cap=peak(c-np.minimum(target, limit)),
                          leaf_projection=peak(residual))


def controls(t, x, v):
    m = t.m
    j = m.npositive
    h = np.column_stack((v[:, j:j+2], -v[:, j:j+2].sum(1)))
    z = t.allocation(x, v)
    ledger = risk.book.detail(t, x, z)
    margins = dict(ledger["margins"])
    signed, i = margins.pop("urgency"), margins.pop("inv")
    room = margins.pop("debt_D")
    limit = capacity(m, x, z)
    strict = np.minimum.reduce(list(margins.values()))
    # Floor has no finite position interval. Keep every account in cash().
    context = t if t.mode == "near" else SimpleNamespace(m=m, extra=False, volume=np.inf)
    errors, margin, wealth, pay = risk.cash(context, x, z)
    if t.mode == "near":
        errors["volume"] = peak(np.maximum(abs(h)-t.volume, 0.))
    else:
        del errors["old_limit"]
    errors.update(debt_floor=peak(np.minimum(room, 0.), room-slack(m, z)),
                  debt_inherited=peak(np.minimum(x[:,11:14]-np.asarray(m.p.debt_floors), 0.)),
                  credit_cash=peak(limit-z['consumption'][:,2]-z['bond_price']*room))
    r = z["hurry"]
    due = (1.-m.late)*z["c"]+m.late*x[:, 5]
    early = m.e*due/m.p.inventory_survival
    errors.update(ledger=peak(ledger["acc"]), position_columns=peak(z["h"]-h),
                  capacity=peak(np.minimum(z["space"], z["mult"]), z["space"]*z["mult"],
                                z["mult"]-v[:, -6:]*m.c0.spot),
                  gross=peak(i+m.qref-m.positive_anchor[17]*np.exp(v[:, 17])),
                  protected=peak(z["physical"]-i-early, z["client"]+z["earmarked"]-early),
                  urgency=peak(signed-base.urgency(m, x, z)),
                  rush=peak(r-np.maximum(signed, 0.), np.minimum(r, r-signed),
                            r*(r-signed), z["U"]-m.u*r),
                  no_charge=peak(np.where(signed <= 0., r, 0.),
                                 np.where(signed <= 0., z["U"], 0.)))
    low = dict(collateral=float(margin.min()), wealth=float(wealth.min()), strict=float(strict.min()),
               consumption_cap=float(limit.min()))
    return z, errors, low, pay, margin, signed


def leaf(t, x, v, z):
    """Terminal linear targets use excess payoffs once, relative to the common anchor."""
    m = t.m
    transfer = (x[:, 14:16]-t.h[:2])*(z["spot"]-x[:, 16])[:, None]
    target = ((x-t.center)/m.scale) @ t.policy.T
    target += (transfer/m.scale[12:14]) @ t.policy[:, 12:14].T
    trial = v[:, :m.npositive].copy()
    trial[:, 19:22] = target[:, 19:22]
    unbounded = m.recover(x, m.positive_anchor*np.exp(trial), z["h"])
    residual = v[:, :m.npositive]-target
    if t.closure == "shared":
        residual[:, 8:11] -= residual[:, 7:8]
    for j, label in enumerate(("sc", "mica", "salt"), 19):
        name = "entry_"+label
        residual[:, j] = (z[name]-unbounded[name])/m.marginal_scale
    desired = target[:, 9].copy()
    if t.closure=='shared':
        desired += v[:, 7]-target[:, 7]
    projected, credit = terminal(m, z, desired, capacity(m, x, z))
    residual[:, 9] = projected
    gap = residual[:, 17].copy()
    residual[:, 17] = np.minimum(gap, z["inv"]/m.qref)
    keep = np.setdiff1d(np.arange(m.npositive), [3, 4, 7])
    edge, desired = stock.projected(target[:, 17], m.positive_anchor[17], m.qref)
    scaled = t.residual(x, v, scaled=True)
    raw = t.residual(x, v, scaled=False)
    require(3+list(t.fixed).index(9)==9, 'Terminal control ordering')
    return dict(**credit, leaf_inventory=stock.validity(z["inv"], gap),
                leaf_target=peak(z["inv"]-desired, v[:, 17]-np.maximum(target[:, 17], edge)),
                leaf_holdings=peak(z["h"]-t.h), leaf_fixed=peak(residual[:, keep]),
                leaf_row=peak(raw[:,9]-projected, scaled[:,9]-projected),
                leaf_raw=peak(raw), leaf_scaled=peak(scaled))


def parent(t, x, z, states, choices, terminal):
    m, n = t.m, len(x)
    y = stock.old.transition(m, x, z, False)
    kept = states.reshape(n, 8, t.ns)
    future = y.reshape(-1, m.ns)
    policy = np.repeat(choices, 2, axis=0)
    f, errors, low, pay, margin, _ = controls(t, future, policy)
    delivered = f["spot"].reshape(n, 16)-z["forward"][:, None]
    errors.update(transfer=peak(pay.reshape(n, 16, 3)-z["h"][:, None, :]*delivered[:, :, None]),
                  inherited=peak(kept[:, :, 14:16]-z["h"][:, None, :2],
                                 kept[:, :, 16]-z["forward"][:, None]),
                  stock_link=peak(kept[:, :, 18]-z["inv"][:, None]),
                  transition=peak(y-m.successors(x, z), y[:, 1::2]-kept),
                  pair=peak(*(a[::2]-a[1::2] for k, a in f.items() if k != "collateral"),
                            np.maximum(0., margin[1::2]-margin[::2])))
    if terminal:
        combine(errors, leaf(t, future, policy, f))
    values, wedge, discount = risk.pricing(m.p, z, f)
    compressed = {k: v[1::2] for k, v in f.items()}
    eta, credit_raw, credit_scaled, error = debt(m, z, f)
    errors["dynamic_complement"] = error
    prices_of_bonds = z["bond_price"][:, None]-discount.sum(1)
    worker = m.p.beta*(z['consumption'][:,0,None]/f['consumption'][:,0].reshape(n,16))**m.p.gamma[0]
    errors["bond_foc"] = peak(prices_of_bonds[:, [0,2]], prices_of_bonds[:,1]-eta,
                              z['bond_price']-worker.mean(1))
    errors["valuation"] = peak(values-risk.src.values(m, z, compressed), values-risk.src.values(m, z, f))
    if t.mode == "near":
        prices, position = risk.intervals(z["h"], values, z["forward"], t.volume, t.unit)
        combine(errors, position)
    else:
        errors["free_futures"] = peak(wedge, values-z["forward"][:, None])
    delta, checks = base.carry(t, x, z, future, f, wedge, discount)
    combine(errors, checks)
    full = {k: a.reshape(n, 16, *a.shape[1:]) for k, a in f.items()}
    compact = {k: a[:, 1::2] for k, a in full.items()}
    normalized, raw = stock.kkt(z["inv"], delta, m.qref, m.pref)
    for scaled, label in ((False, "raw"), (True, "scaled")):
        eq = m.conditions(x, z, full, scaled, m.prob).reshape(n, m.nu)
        eq8 = m.conditions(x, z, compact, scaled, t.prob).reshape(n, m.nu)
        errors["twins_"+label] = peak(eq-eq8)
        errors["stock_derivative_"+label] = peak(eq[:, 19]-delta/(m.pref if scaled else 1.))
        errors["e35_"+label] = peak(eq[:,8]-eta/(m.p.beta if scaled else 1.))
        eq[:, 8] = credit_scaled if scaled else credit_raw
        eq[:, 19] = normalized if scaled else raw
        if t.mode == "near":
            eq[:, 10:13] = prices/np.array([m.c0.spot, m.c0.q, m.c0.q]) if scaled else prices
        submitted = t.equations(x, z, compressed, scaled)
        errors["fold_"+label] = peak(submitted[:, :m.nu]-eq)
        errors[label] = peak(eq, submitted)
    return errors, low


def tree(t, x, v):
    """Check all nodes without changing states. Count hits only on the stored eight-way tree."""
    m = t.m
    require(t.id==6 and t.mode in ('free','near') and t.closure in ('worker','shared') and
            not t.extra and t.lam==1. and m.ns==27 and t.nu==32 and
            tuple(m.p.debt_floors)==(-.5,-.5,-.5) and m.c0.output>0. and m.p.beta>0. and
            np.array_equal(m.eps, np.asarray(list(product((-1.,1.), repeat=4)))) and
            np.array_equal(m.prob, np.full(16,1./16.)) and np.array_equal(t.prob, np.full(8,1./8.)) and
            np.array_equal(m.p.shock_scales,np.asarray(m.primitive)*[.25,1.,1.,1.]) and
            m.p.shock_persistence[3]>=0. and m.p.shock_scales[3]>0. and
            peak(t.policy[:,[3,14,15]])<=1.e-10, 'Fixed rolling setup, floors and shock law')
    maximum = dict(initial=peak(t.s-x[0][0]))
    minimum = {}
    d = len(v)-1
    require(d>0 and len(x)==d+1, 'Complete dynamic and terminal layers')
    counts = [0,0]
    for j,(s,u) in enumerate(zip(x,v,strict=True)):
        require(s.shape==(8**j,t.ns) and u.shape==(8**j,t.nu), 'Full state support')
        width = 80 if j<d else 768
        for k in range(0,len(s),width):
            stop = min(k+width,len(s))
            a,b = s[k:stop],u[k:stop]
            z,e,l,*_ = controls(t,a,b)
            counts[int(j==d)] += int(np.sum(abs(slack(m,z))<=T['raw']))
            combine(maximum,e)
            combine(minimum,l,True)
            if j<d:
                sl = slice(8*k,8*stop)
                e,l = parent(t,a,z,x[j+1][sl],v[j+1][sl],j+1==d)
                combine(maximum,e)
                combine(minimum,l,True)
            else:
                combine(maximum,leaf(t,a,b,z))
    failed = {k:w for k,w in maximum.items() if not w<=threshold(k)}
    bad = {k:w for k,w in minimum.items() if not w>0.}
    dynamic, terminal_peak = maximum['dynamic_complement'],maximum['leaf_complement']
    return dict(failed=failed,bad=bad,minimum=min(minimum.values()),branches=16*(8**d-1)//7,
                raw=maximum['raw'],scaled=maximum['scaled'],maximum=max(maximum.values()),
                dynamic_binding=counts[0],leaf_binding=counts[1],
                dynamic_peak=dynamic,leaf_peak=terminal_peak,complementarity=max(dynamic,terminal_peak))
