"""#816. Signed, per-address D residuals for one fully reconstructed opening.

The solver returns projected residuals. The pre-projection structural gradients
are intermediate diagnostics, not additional zero restrictions. The caller
performs the #606 native 16-way check_sign and authenticates both openings.
"""
from pathlib import Path

import numpy as np

from . import dispatch_local_audit as local
from .record import ROOT, require


FILES = list(dict.fromkeys([*local.FILES, Path(__file__).resolve(),
                            ROOT / "tests/test_lc_dispatch_v2_residuals.py"]))
STATIC = ("ces_index", "worker_labor", "bond_clearing")
SHADOW = ("mature", "build_1", "build_2", "ramp_1", "ramp_2")
ROUTES = ("sc", "mica", "salt")
CELLS = tuple("capacity_"+a+"_"+k for a in ("own", "toll") for k in ROUTES)
ROWS = (*STATIC, "output", "investment", "order", "bond_W", "bond_I", "bond_D_kkt", "bond_F",
        "futures_price_projection", "position_I_projection", "position_D_projection",
        *("shadow_"+k for k in SHADOW), "plan_H", "free_stock_kkt", "due_shadow",
        *("activity_"+k for k in ROUTES), "ore_carry_sc", "ore_carry_mica", *CELLS)
# Free wage, spot and worker consumption (controls 3,4,7) are solved by
# STATIC. Other coordinates follow the worker closure's fixed control order.
LEAF = (*STATIC, "target_output_mc", "target_investment", "target_order", "target_forward",
        "target_bond_price", "target_consumption_I", "target_consumption_D_cap", "target_consumption_F",
        *("target_shadow_"+k for k in SHADOW), "target_plan_H", "target_free_stock_floor",
        "target_due_shadow", *("target_entry_"+k for k in ROUTES), "target_pressure_sc",
        "target_pressure_mica", "target_position_I", "target_position_D", *CELLS)
COUNTS = (1, 8, 64, 512, 4096)
TOL = 1.e-8
STATE = 1.e-11


def _close(a, b, name, tol=TOL):
    require(np.shape(a) == np.shape(b) and np.isfinite(a).all() and np.isfinite(b).all()
            and np.max(np.abs(a-b)) <= tol, name)


def _layout(t, X, V):
    m = t.m
    require(len(X) == len(V) == 5 and (t.ns, t.nu, m.nu, m.npositive) == (27, 32, 26, 24)
            and (t.ix, t.mode, t.closure, t.extra, t.lam) == (1, "near", "worker", False, 1.)
            and t.clock is m and m.storage and m.carry and not hasattr(m, "guard_rho")
            and (m.e, m.late, m.tau, m.pickup_r, m.title_excluded, m.loss) ==
            (.25, .25, .5, .09375, 0., .99) and m.flex_k == m.u > 0.
            and np.array_equal(t.fixed, np.delete(np.arange(26), [3, 4, 7]))
            and np.array_equal(t.prob, np.full(8, .125))
            and np.array_equal(m.prob, np.full(16, .0625)), "Original BOTH i1_near worker layout")
    for n, x, v in zip(COUNTS, X, V, strict=True):
        for a, w in ((x, 27), (v, 32)):
            require(a.shape == (n, w) and a.dtype == np.float64 and np.isfinite(a).all(),
                    "Complete finite layers in original order")
    _close(t.s, X[0][0], "Reconstructed collateral root", STATE)


def _static(m, z):
    p = m.p
    ces = (1.-z["omega"])*z["p0"]**(1.-p.epsilon)+z["omega"]*z["pb"]**(1.-p.epsilon)-1.
    supply = z["w"]-p.labor_weight*z["nw"]**p.labor_elasticity_power*z["consumption"][:, 0]**p.gamma[0]
    return np.column_stack((ces, supply, z["raw_bond_sum"]))


def _investment(m, x, z, expected):
    """Mature stock, two construction stages and two ramp stages, in this order."""
    p = m.p
    j = z["j"]
    delta = 1.-p.depreciation
    active = np.column_stack([z["a_"+k] for k in ROUTES])
    capital = x[:, 6]+x[:, 9:11]@p.ramp_weights
    rate = active/capital[:, None]
    op = m.cscale*capital[:, None]*rate**m.eta/m.eta
    adjustment = .5*m.chi*(active-x[:, 20:23])**2/capital[:, None]
    rent = (((m.eta-1)*op+adjustment)@m.shares)/capital
    dj = m.change*(j-x[:, 8])
    invest = p.pj_bar*np.exp(x[:, 2])+p.chi_j*j+p.congestion*x[:, 7:9].sum(1)+dj-expected[:, 2]
    shadow = z["shadow"]
    queue = np.column_stack((
        shadow[:, 0]-rent-delta*expected[:, 0],
        shadow[:, 1]+p.congestion*j-expected[:, 3],
        shadow[:, 2]+p.congestion*j-expected[:, 1]-dj,
        shadow[:, 3]-p.ramp_weights[0]*rent-delta*expected[:, 4],
        shadow[:, 4]-p.ramp_weights[1]*rent-delta*expected[:, 0]))
    return invest, queue


def _moments(m, z, f):
    """Conditional expectations use the actual producer kernel, not the bond price."""
    p = m.p
    w = (p.beta/8.)*(z["consumption"][:, None, :]/f["consumption"])**np.asarray(p.gamma)
    owner = w[:, :, 1]
    H = (owner*(z["planned"][:, None]-f["q"])).sum(1)
    ore = z["raw_rho"]+m.kB*z["raw_end"]-(owner[:, :, None]*f["raw_rho"]).sum(1)
    shadow = (owner[:, :, None]*f["shadow"]).sum(1)
    bonds = z["bond_price"][:, None]-w.sum(1)
    gain = f["spot"]-z["forward"][:, None]
    marginal = (w[:, :, 1:]*gain[:, :, None]).sum(1)
    values = z["forward"][:, None]+marginal/w[:, :, 1:].sum(1)
    return H, ore, shadow, bonds, values


def _check_dynamic(t, x, v, z, y, u, child, signed):
    m, p, n = t.m, t.m.p, len(x)
    checks = local._production(t, x, v, z, y, u)
    require(checks["production"] <= TOL and checks["production_scaled"] <= TOL
            and checks["order_carry"] <= STATE, "#736 production, line entry and order carry")
    f = {k: a.reshape(n, 8, *a.shape[1:]) for k, a in child.items()}
    # Bare gradients can be nonzero at borrowing, inventory and position bounds.
    bare = m.conditions(x, z, f, False, t.prob).reshape(n, 26)
    H, ore, shadows, bonds, values = _moments(m, z, f)
    investment, queue = _investment(m, x, z, shadows)
    _close(bare[:, :3], _static(m, z), "Static rows")
    _close(bare[:, 4], investment, "Construction start")
    _close(bare[:, 6:10], bonds, "Four unprojected bond conditions")
    _close(bare[:, 13:18], queue, "Five queue values")
    _close(bare[:, 18], H, "Discounted plan equation")
    _close(bare[:, 24:26], ore, "Both ore storage equations")
    _close(y[:, 17], np.repeat(z["planned"], 8), "Common inherited H", STATE)
    scaled = m.conditions(x, z, f, True, t.prob).reshape(n, 26)
    _close(scaled[:, 18], H/m.qref, "Plan normalization")
    _close(scaled[:, 24:26], ore/m.kR, "Ore normalization")
    raw, norm = bare.copy(), scaled.copy()
    for col, slack, qref, pref in (
            (8, z["next_bonds"][:, 2]-p.debt_floors[2], m.c0.output, p.beta),
            (19, z["inv"], m.qref, m.pref)):
        norm[:, col], raw[:, col] = local.screen.stock.kkt(slack, bare[:, col], qref, pref)
    prices, _ = local.screen.risk.intervals(z["h"], values, z["forward"], t.volume, t.unit)
    raw[:, 10:13] = prices
    norm[:, 10:13] = prices/np.array([m.c0.spot, m.c0.q, m.c0.q])
    cells = np.minimum(z["mult"]/m.c0.spot, z["space"]/(m.c0.q*np.r_[m.other, m.ded*m.mix]))
    for index, eq in enumerate((raw, norm)):
        _close(signed[:, index], np.column_stack((eq, cells)), "Projected rows and six normalized slots")


def _layer(t, x, v, successor):
    if successor is None:
        equations = [t.residual(x, v, scaled=mode) for mode in (False, True)]
        signed = np.stack(equations, axis=1)
        _close(signed[:, 0, :3], _static(t.m, t.allocation(x, v)), "Leaf clearing")
        scale = np.ones(32)
        scale[1:3] = t.m.c0.wage, t.m.c0.output
        _close(signed[:, 0]/scale, signed[:, 1], "Only leaf labor and bond clearing change scales")
    else:
        y, u = successor
        z = t.allocation(x, v)
        _close(t.move(x, z).reshape(-1, 27), y, "Eight retained successors in original order", STATE)
        child = t.allocation(y, u)
        signed = np.stack([t.equations(x, z, child, mode) for mode in (False, True)], axis=1)
        _check_dynamic(t, x, v, z, y, u, child, signed)
    require(signed.shape == (len(x), 2, 32) and signed.dtype == np.float64
            and np.isfinite(signed).all(), "Complete real signed residuals")
    return signed


def rows(t, X, V):
    """Return (4681, 2, 32), layer order 0..4 and scale order raw, scaled."""
    _layout(t, X, V)
    status = t.measure(X, V)
    out = np.empty((sum(COUNTS), 2, 32))
    offset = 0
    for j, n in enumerate(COUNTS):
        block = out[offset:offset+n]
        for i in range(0, n, 512):
            sl = slice(i, i+512)
            branch = slice(8*i, 8*(i+512))
            after = (X[j+1][branch], V[j+1][branch]) if j < 4 else None
            block[sl] = _layer(t, X[j][sl], V[j][sl], after)
        peak = np.abs(block).max(axis=(0, 2))
        _close(peak, np.array([status["raw"][j], status["score"][j]]), "Signed layer norms", STATE)
        offset += n
    maximum = np.abs(out).max()
    _close(maximum, status["limit"], "Original maximum, not step merit", STATE)
    require(maximum <= TOL and status["limit"] <= TOL, "Frozen baseline must satisfy original tolerance")
    return out
