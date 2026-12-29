"""#815. Full native-sign re-expansion for the dated spodumene receipt."""
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import (dispatch_arrival_accounts as accounts, dispatch_arrival_model as model,
               dispatch_buffer_audit as base)
from .record import ROOT, require


old = base.old
credit, risk, stock, timed = old.credit, old.risk, old.stock, old.timed
peak, combine, ck = old.peak, old.combine, old.ck
FILES = list(dict.fromkeys([*base.FILES, *accounts.FILES, *model.FILES, Path(__file__).resolve(),
                            ROOT/"tests/test_lc_dispatch_arrival_audit.py"]))
WIDTHS = ((27, 33), (28, 33), (28, 33), (28, 32), (27, 32))
SIGNS = np.array(list(product((-1., 1.), repeat=4)))
ALIASES = dict(base.ALIASES, arrival_link="transition", arrival_kernel="kernel",
               arrival_twins="pair", ore_raw="raw", ore_scaled="scaled",
               lock_raw="raw", lock_scaled="scaled", cross_raw="raw", cross_scaled="scaled")
ALIASES.update({"arrival_"+s: "ledger" for s in ("quantity", "shadow", "balance", "cost", "cash")})


def _layout(t, X, V, key):
    core, m = t.inner, t.m
    old.old.informed._index(key["sign"], range(1, 16, 2))
    require(t.level == 1. and model.WIDTHS == WIDTHS and len(X) == len(V) == 5
            and t.start.shape == (1, 27) and np.isfinite(t.start).all()
            and m is core.m is core.clock and (m.ns, m.nu, core.ns, core.nu) == (27, 26, 27, 32)
            and (core.ix, core.mode, core.lam, core.closure, core.extra) == (1, "near", 1., "worker", False)
            and (m.e, m.late, m.tau, m.pickup_r, m.title_excluded) == (.25, .25, .5, .09375, 0.)
            and (m.loss, m.p.inventory_survival, m.p.storage_linear, m.p.storage_quadratic) ==
            (.99, .99, .02, .05) and m.flex_k == m.u > 0. and m.storage
            and min(m.qref, m.pref, core.volume, core.unit, m.kB, m.kR) > 0.
            and np.array_equal(m.eps, SIGNS) and np.array_equal(m.prob, np.full(16, 1./16))
            and np.array_equal(core.prob, np.full(8, 1./8)), "Original D BOTH and native signs")
    for j, ((ns, nu), x, v) in enumerate(zip(WIDTHS, X, V, strict=True)):
        for arr, width in ((x, ns), (v, nu)):
            require(arr.shape == (8**j, width) and arr.dtype == np.float64 and np.isfinite(arr).all(),
                    "Complete finite original tree and dated lock coordinates")


def _ore(m, z, full, discount, posted):
    """Rebuild both raw Euler rows and any dated order, using the producer's own kernel."""
    n = len(z["consumption"])
    now, later = z["consumption"][:, None, 1], full["consumption"][:, :, 1]
    rho = full["raw_rho"]
    require(later.shape == (n, 16) and rho.shape == (n, 16, 2) and discount.shape == (n, 16, 3)
            and min(now.min(), later.min(), m.kR) > 0., "Full producer consumption and ore support")
    M = m.p.beta*(now/later)**m.p.gamma[1]
    future = M[:, :, None]*rho
    present = z["raw_rho"]+m.kB*z["raw_end"]
    euler = present-future.mean(1)
    check = dict(arrival_kernel=peak(discount[:, :, 0]-M/16),
                 arrival_twins=peak(M[:, ::2]-M[:, 1::2], future[:, ::2]-future[:, 1::2],
                                    future.mean(1)-future[:, 1::2].mean(1)),
                 ore_raw=peak(euler), ore_scaled=peak(euler/m.kR))
    if posted is None:
        return euler, None, check
    require(posted.shape == z["posted_sc"].shape == (n,), "One order per parent")
    cost = m.kR*(posted-1.)
    marginal = M*(cost[:, None]-rho[:, :, 0])
    lock = marginal.mean(1)
    cross = cost*M.mean(1)-present[:, 0]
    check.update(arrival_link=peak(z["posted_sc"]-posted, full["raw_buy"][:, :, 0]-posted[:, None]),
                 arrival_twins=max(check["arrival_twins"], peak(marginal[:, ::2]-marginal[:, 1::2],
                                   lock-marginal[:, 1::2].mean(1), lock-cross-euler[:, 0])),
                 lock_raw=peak(lock), lock_scaled=peak(lock/m.kR),
                 cross_raw=peak(cross), cross_scaled=peak(cross/m.kR))
    return euler, lock, check


def _successors(core, x, v, z, states):
    """All 16 children receive their own parent's undisturbed scalar order."""
    n = len(x)
    original = timed.transition(core, x[:, :27], z)
    booked = v.shape[1] == 33
    require(states.shape == (8*n, 27+int(booked)), "Width matches the dated parent decision")
    if booked:
        locks = np.broadcast_to(v[:, None, 32:33], (n, 16, 1))
        return np.concatenate((original, locks), axis=2)
    return original


def _parent(t, x, v, z, states, choices, terminal):
    core, m, n = t.inner, t.m, len(x)
    original = x[:, :27]
    y = _successors(core, x, v, z, states)
    kept = states.reshape(n, 8, -1)
    future = y.reshape(16*n, -1)
    policy = np.repeat(choices, 2, axis=0)
    f, errors, low, pay, margin, _ = accounts.controls(t, future, policy)
    delivered = f["spot"].reshape(n, 16)-z["forward"][:, None]
    errors.update(
        transfer=peak(pay.reshape(n, 16, 3)-z["h"][:, None, :]*delivered[:, :, None]),
        inherited=peak(kept[:, :, 14:16]-z["h"][:, None, :2], kept[:, :, 16]-z["forward"][:, None]),
        stock_link=peak(kept[:, :, 18]-z["inv"][:, None]),
        transition=peak(y[:, :, :27]-m.successors(original, z), y[:, 1::2]-kept),
        transition_plan=peak(kept[:, :, 17]-z["planned"][:, None]),
        queue=peak(y[:, 1::2, [0, 23, 24]]-kept[:, :, [0, 23, 24]]),
        shock=peak((kept[:, :, 0]-kept[:, :, 23])/m.now-m.primitive[0]*m.eps[None, 1::2, 0]),
        shock_all=old.signed._innovation_error(m, original, states[:, :27]),
        pair=peak(*(a[::2]-a[1::2] for k, a in f.items() if k != "collateral"),
                  np.maximum(0., margin[1::2]-margin[::2])),
        paid_carry=peak(f["held_old"].reshape(n, 16)-z["held"][:, None]))
    if terminal:
        combine(errors, old.leaf.leaf(core, future, policy, f))
    combine(errors, base.local._production(core, original, v[:, :32], z, states[:, :27], choices[:, :32]))
    values, wedge, discount = risk.pricing(m.p, z, f)
    compressed = {k: a[1::2] for k, a in f.items()}
    eta, credit_raw, credit_scaled, error = credit.debt(m, z, f)
    errors["dynamic_complement"] = error
    bond = z["bond_price"][:, None]-discount.sum(1)
    worker = m.p.beta*(z["consumption"][:, 0, None]/f["consumption"][:, 0].reshape(n, 16))**m.p.gamma[0]
    errors["bond_foc"] = peak(bond[:, [0, 2]], bond[:, 1]-eta, z["bond_price"]-worker.mean(1))
    errors["valuation"] = peak(values-risk.src.values(m, z, compressed), values-risk.src.values(m, z, f))
    prices, position = risk.intervals(z["h"], values, z["forward"], core.volume, core.unit)
    combine(errors, position)
    delta, checks = credit.base.carry(core, original, z, future[:, :27], f, wedge, discount)
    combine(errors, checks)
    full = {k: a.reshape(n, 16, *a.shape[1:]) for k, a in f.items()}
    compact = {k: a[:, 1::2] for k, a in full.items()}
    normalized, raw = stock.kkt(z["inv"], delta, m.qref, m.pref)
    posted = v[:, 32] if v.shape[1] == 33 else None
    ore, lock, checks = _ore(m, z, full, discount, posted)
    combine(errors, checks)
    for scaled, label in ((False, "raw"), (True, "scaled")):
        eq = m.conditions(original, z, full, scaled, m.prob).reshape(n, m.nu)
        combine(errors, old.derivative.check(m, original, z, full, eq, scaled))
        eq8 = m.conditions(original, z, compact, scaled, core.prob).reshape(n, m.nu)
        scale = m.kR if scaled else 1.
        errors["twins_"+label] = peak(eq-eq8, eq[:, 24:26]-ore/scale)
        errors["stock_derivative_"+label] = peak(eq[:, 19]-delta/(m.pref if scaled else 1.))
        errors["e35_"+label] = peak(eq[:, 8]-eta/(m.p.beta if scaled else 1.))
        eq[:, 8] = credit_scaled if scaled else credit_raw
        eq[:, 19] = normalized if scaled else raw
        eq[:, 10:13] = prices/np.array([m.c0.spot, m.c0.q, m.c0.q]) if scaled else prices
        complete = np.column_stack((eq, base._cells(m, z)))
        if lock is not None:
            complete = np.column_stack((complete, lock/scale))
        submitted = t.equations(x, z, compressed, scaled)
        require(submitted.shape == complete.shape == v.shape, "All dated rows")
        errors["fold_"+label] = peak(submitted-complete)
        errors[label] = peak(complete, submitted)
    return errors, low


def _sign(t, X, V, key, sign):
    m = t.m
    root = X[0][0]
    measured = root[18]+m.e*root[19]/m.loss+m.pickup_r*(root[19]-(1.-m.late)*root[5])/m.late
    maximum = dict(initial=peak(root-t.start[0], measured-key["cover"]*m.c0.q))
    minimum, margins, branches, orders = {}, [], 0, 0
    for j, (a, b) in enumerate(zip(X, V, strict=True)):
        blocks = []
        width = 768 if j == 4 else 80
        for i in range(0, len(b), width):
            sl = slice(i, i+width)
            x, v = a[sl], b[sl]
            z, errors, low, *_ = accounts.controls(t, x, v)
            if x.shape[1] == 28:
                low["inherited_sc"] = float(x[:, 27].min())
            if v.shape[1] == 33:
                low["posted_sc"] = float(v[:, 32].min())
                orders += len(v)
            combine(maximum, errors)
            combine(minimum, low, True)
            blocks.append((credit.slack(m, z), z["fee"]-m.share*z["U"], z["fee"], z["inv"]))
            if j == 4:
                combine(maximum, old.leaf.leaf(t.inner, x, v, z))
                continue
            sub = slice(8*i, 8*(i+width))
            errors, low = _parent(t, x, v, z, X[j+1][sub], V[j+1][sub], j == 3)
            combine(maximum, errors)
            combine(minimum, low, True)
            branches += len(x)*16
        margins.append(base._margins(m, j, blocks))
    limit = float(t.measure(X, V)["limit"])
    require(branches == 16*(1+8+64+512) and orders == 1+8+64 and np.isfinite(limit)
            and all(np.isfinite(list(r.values())).all() for r in (maximum, minimum, *margins)),
            "Every native edge, lock and strict margin")
    failed = {k: f for k, f in maximum.items() if f > ck.threshold(ALIASES.get(k, k))}
    bad = {k: f for k, f in minimum.items() if f <= 0.}
    ok = limit <= ck.threshold("raw") and not failed and not bad and not any(
        r["nonpositive"] or r["over"] for r in margins)
    return dict(sign=sign, fraction=1., branches=branches, orders=orders, passed=bool(ok),
                failed=failed, bad=bad, maxima=maximum, minima=minimum, limit=limit, margins=margins)


def _rebuild(t, V):
    layers = [t.start.copy()]
    for j, v in enumerate(V[:-1]):
        x = layers[-1]
        y = t.move(x, t.allocation(x, v))
        width = WIDTHS[j+1][0]
        require(y.shape == (len(x), 8, width) and np.isfinite(y).all(), "Eight retained successors")
        layers.append(y.reshape(-1, width))
    return layers


def verify(t, X, V, key):
    """Audit the final policy under each original opening, restoring the signed start."""
    _layout(t, X, V, key)
    saved = t.start
    signs = (key["sign"], key["sign"]-1)
    rows = []
    try:
        for side, sign in enumerate(signs):
            expected = base._opening(SimpleNamespace(core=t.inner, m=t.m), key, sign)[:27]
            if not side:
                require(peak(saved[0]-expected, X[0][0]-expected) <= ck.threshold("initial"),
                        "Original positive collateral opening")
            t.start = expected[None].copy()
            rebuilt = _rebuild(t, V)
            for j, (given, layer) in enumerate(zip(X, rebuilt, strict=True)):
                diff = given-layer
                diff[:, 3] -= side*2.*t.m.p.shock_scales[3]*t.m.p.shock_persistence[3]**j
                old.arrival.rr.close(diff, 0., old.arrival.b.K["state"])
            rows.append(_sign(t, rebuilt, V, key, sign))
    finally:
        t.start = saved
    require(tuple(r["sign"] for r in rows) == signs, "Both #607 collateral endpoints")
    return rows
