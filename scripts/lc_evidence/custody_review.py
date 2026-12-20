"""Independent cohort, order valuation, calendar and LP review of 51a/b."""
import argparse
import csv
import json
from calendar import monthrange
from datetime import date
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import batch_custody as bc, custody_matching as cm
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, intake,
                     months, private_directory, read, require, rows, write_json)

OUT = VERIFY / "lc_evidence_custody_review_20261220.json"
FILES = [*cm.FILES, cm.OUT, Path(__file__).resolve()]
CALENDARS = ("weekly_last", "weekly_nearest", "monthly", "renamed")
TITLES = ("all", "seller")
METHODS = ("bounded", "uncapped", "free")
RULES = [*bc.FILES, bc.OUT]


def save_rules(out):
    """Regenerate one small policy at a time. The original file stored loadings only."""
    private_directory(out)
    sig = fingerprints(RULES)
    cases = []
    for j, case in enumerate(bc.designs()):
        _, s, _ = bc.solve(case)
        cases.append(dict(id=j, case=case, policy=s["policy"].tolist(),
                          holdings=s["holdings"].tolist(), transition=s["transition"].tolist()))
        print("Rules", j, flush=True)
    require(sig == fingerprints(RULES), "Source changed")
    write_json(out/"rules.json", dict(sha256_lf=sig, cases=cases))


def vintage(case, old2, old1, new, a):
    """Start with a dated order, deposit each finished batch when made."""
    l, e, r = (case[k] for k in ("second", "advance", "early_second"))
    def batches(c):
        first, second = (1-l)*c, l*c
        return dict(now1=(1-e)*first, now2=(1-e)*(1-r)*second,
                    early1=e*first/a, early2=e*(1-r)*second/a, early3=r*second/a**2)
    u, v, w = map(batches, (old2, old1, new))
    ordinary = v["now1"]+u["now2"]
    one, two, kept = w["early1"]+v["early2"], w["early3"], a*v["early3"]
    initial = v["early1"]+u["early2"]+v["early3"]+a*u["early3"]
    due = (1-l)*old1+l*old2
    return dict(initial=initial, one=one, two=two, old=kept, ordinary=ordinary,
                due=due, held=one+two+kept, born=ordinary+one+two)


def maxabs(*arrays):
    return max(float(np.max(np.abs(v))) for v in arrays)


def ledger(m, case, x, z):
    """Rebuild two production accounts and both household budgets in levels."""
    p, d, tau, l = m.p, m.share, case["processing"], case["second"]
    a = p.inventory_survival
    c2 = (x[:, 19]-(1-l)*x[:, 5])/l
    t = vintage(case, c2, x[:, 5], z["c"], a)
    v, e = t["ordinary"], t["one"]+t["two"]
    q, f, price = z["q"], z["ds"], z["spot"]
    client = t["held"]*tau
    seller = t["held"]-client
    proc = tau*t["born"]
    long = a*(x[:, 18]+(1-tau)*t["initial"])+q-proc
    paid = long-z["inv"]-seller-f-(1-tau)*t["due"]
    toll = a*t["initial"]*tau+proc-client-tau*t["due"]
    stock = maxabs(z["one"]-t["one"], z["two"]-t["two"], z["kept"]-t["old"],
                   z["earmarked"]-seller, z["client"]-client, z["toll"]-proc,
                   z["physical"]-seller-client-z["inv"], z["ordinary"]-v,
                   z["fresh"]-t["born"], z["delivered"]-t["born"]-f, paid, toll,
                   t["due"]-v-a*(t["initial"]-t["old"]/a))
    R = m.u*np.maximum(0., d*(v+f)-a*x[:, 18])
    surcharge = m.xi*(proc-m.theta*q)
    mat = p.m_bar*np.exp(x[:, 1])*.5
    fee = price+surcharge-mat
    # Charge the surviving carried lot storage only. It was already paid for.
    invoice = (price*(f+(1-tau)*v)+fee*tau*v+
               ((1-tau)*(price-d*R)+tau*(fee-d*R))*e)
    s = p.storage_linear
    production = (2*mat*q + p.alpha_q/(1+p.nu_q)*q*(q/z["capacity"])**p.nu_q+
                  p.adjustment_q/2*(q-x[:, 4])**2)
    j = z["j"]
    capex = j*(p.pj_bar*np.exp(x[:, 2])+p.chi_j*j/2+
               p.congestion*x[:, 7:7+m.l].sum(axis=1))
    extra = .5*(m.k*(q-x[:, 17])**2+m.xi*(proc-m.theta*q)**2+R**2/m.u)
    free_cost = s*z["inv"]+p.storage_quadratic*z["inv"]**2/2
    planning = .5*p.adjustment_c*(z["c"]-x[:, 5])**2
    use = z["consumption"][:, 1:3]+z["bond_price"][:, None]*z["next_bonds"][:, 1:3]
    use -= x[:, m.bslice][:, 1:3]+x[:, m.hslice]*(price-x[:, m.findex])[:, None]
    industrial = (use[:, 0]+z["w"]*q/p.al+production-mat*proc+capex+extra+free_cost-invoice)
    revenue = z["pb"]*p.ab*p.fixed_factor**p.phi*z["nd"]**p.labor_share*f**p.alpha_s*t["due"]**p.alpha_c
    downstream = (use[:, 1]+z["w"]*z["nd"]+invoice+mat*proc+s*t["held"]+planning-revenue)
    cash = maxabs(industrial, downstream, z["charge"]-surcharge, z["fee"]-fee,
                  z["U"]-R, z["extra"]-extra, z["storage"]-free_cost, z["ac"]-planning)
    return stock, cash


def derivative(m, case, x, z, f, g):
    """Complex derivative of the three dated price-taking expenditures, no shadow."""
    p = m.p
    a, l, r, e, tau = p.inventory_survival, case["second"], case["early_second"], case["advance"], case["processing"]
    n, k = len(x), len(m.prob)

    def receipt(y, ordinary, advance, carried):
        mat = y["m"]/2
        regular = (1-tau)*y["spot"]+tau*(y["fee"]+mat)
        return regular*ordinary+(regular-m.share*y["U"])*advance+p.storage_linear*(advance+carried)

    def production(y, extra):
        return (y["pb"]*p.ab*p.fixed_factor**p.phi*y["nd"]**p.labor_share*
                y["ds"]**p.alpha_s*(y["due"]+extra)**p.alpha_c)

    def present(y, cash, steps):
        proba = m.prob if steps == 1 else np.outer(m.prob, m.prob).ravel()
        wt = (y["consumption"][:, 2].reshape(n, -1)/z["consumption"][:, 2, None])**(-p.gamma[2])
        return p.beta**steps*((wt*cash.reshape(n, -1))@proba)

    eps = 1e-18
    dx = 1j*eps
    first, last = (1-l)*dx, l*dx
    today = (.5*p.adjustment_c*(z["c"]+dx-x[:, 5])**2+
             receipt(z, 0., e*first/a+r*last/a**2, 0.))
    carried = r*last/a
    tomorrow = (receipt(f, (1-e)*first, e*(1-r)*last/a, carried)-production(f, first)
                +.5*p.adjustment_c*(f["c"]-np.repeat(z["c"]+dx, k))**2)
    final = receipt(g, (1-e)*(1-r)*last, 0., 0.)-production(g, last)
    derivative = (today+present(f, tomorrow, 1)+present(g, final, 2)).imag/eps
    omitted = present(f, np.full(n*k, p.storage_linear)*carried, 1).imag/eps
    return derivative, omitted


def reshape(z, n):
    return {k: v.reshape(n, -1, *v.shape[1:]) for k, v in z.items()}


def identity(m, case, rule, x, amplitude):
    def next_nodes(x, z):
        a = m.successors(x, z)
        a[:, :, :4] = (np.asarray(m.p.shock_persistence)*x[:, None, :4]+
                       amplitude*np.asarray(m.p.shock_scales)*m.eps[None, :, :])
        return a.reshape(-1, m.ns)
    z = rule(x)
    u = next_nodes(x, z)
    f = rule(u)
    v = next_nodes(u, f)
    g = rule(v)
    n, k = len(x), len(m.prob)
    l, p = case["second"], m.p
    supplied, missing_fee = derivative(m, case, x, z, f, g)
    raw = m.conditions(x, z, reshape(f, n), False).reshape(n, -1)
    future = m.conditions(u, f, reshape(g, n*k), False).reshape(n*k, -1)
    M = p.beta*(f["consumption"][:, 2].reshape(n, k)/z["consumption"][:, 2, None])**-p.gamma[2]
    eliminated = raw[:, 5]+(1-l)*raw[:, -1]+l*((M*future[:, -1].reshape(n, k))@m.prob)
    stock = cash = transit = 0.
    for states, action, successors in [(x, z, u), (u, f, v), (v, g, None)]:
        a, b = ledger(m, case, states, action)
        stock, cash = max(stock, a), max(cash, b)
        if successors is not None:
            due = (1-l)*action["c"]+l*states[:, 5]
            transit = max(transit, maxabs(
                successors[:, 19]-np.repeat(due, k),
                successors[:, 5]-np.repeat(action["c"], k),
                successors[:, 18]-np.repeat(action["inv"], k)))
    return dict(stock=stock, cash=cash, transit=transit,
                eliminated=maxabs(eliminated-supplied),
                direct=maxabs(bc.independent_order(m, x, z, f, g)-supplied),
                order_residual=maxabs(supplied), missed_storage=maxabs(missing_fee))


def rule_checks(case, stored):
    m = bc.Custody(**case)
    h = np.asarray(stored["holdings"])
    center = m.center.copy()
    center[m.hslice] = h[:2]
    def rule(x):
        controls = m.positive_anchor*np.exp(((x-center)/m.scale)@np.asarray(stored["policy"]).T)
        return m.recover(x, controls, np.tile(h, (len(x), 1)))
    anchor = identity(m, case, rule, center[None], 0.)
    x = np.tile(center, (16, 1))
    x[:, :4] += m.eps*np.array(m.p.shock_scales)
    live = identity(m, case, rule, x, 1.)
    for test in (anchor, live):
        require(max(test[k] for k in ("stock", "cash", "transit", "eliminated", "direct")) < 1e-10,
                "Reconstructed ledgers or Euler equality")
    require(anchor["order_residual"] < 1e-10, "Steady order")
    return anchor, live


def ratio_range(num, n, den, d):
    """Exact support ratios for common linear signs, conditional on a positive denominator."""
    require(den > abs(d).sum(), "Nonpositive production lower endpoint")

    def maximum(value, weights):
        # On an interval between switches of sign(weights-r*d), the root
        # is a ratio at those signs. Iterate and verify the support function.
        r = value/den
        for _ in range(80):
            witness = np.sign(weights-r*d)
            r = (value+(weights*witness).sum())/(den+(d*witness).sum())
            if abs(value-den*r+abs(weights-r*d).sum()) < 1e-12:
                return float(r)
        raise ValueError("Support ratio")
    return [-maximum(-num, -n), maximum(num, n)]


def growth(value, loads):
    """Adjacent level ratios. The overlapping 68 innovations are shared.

    The oldest innovation is allowed to be zero, also covering finite paths
    started at the anchor no more than 69 months ago.
    """
    current = np.vstack((loads, np.zeros_like(loads[0])))
    lagged = np.vstack((np.zeros_like(loads[0]), loads))
    return ratio_range(value, current, value, lagged)


def impulse(m, sol, coeff, published):
    """Check the stored kernels also embed the inherited C from each earlier month."""
    B = np.eye(m.ns, 4)*(np.array(m.p.shock_scales)/m.scale[:4])
    loads, transition = [], np.array(sol["transition"])
    for _ in range(69):
        z = np.array(sol["policy"])@B
        loads.append(m.positive_anchor[[0, 2, 17], None]*z[[0, 2, 17]])
        B = transition@B
    q, c, inv = np.transpose(np.array(loads), (1, 0, 2))
    c1 = np.vstack([np.zeros((1, 4)), c[:-1]])
    c2 = np.vstack([np.zeros((1, 4)), c1[:-1]])
    case = sol["case"]
    t = vintage(case, c2, c1, c, m.loss)
    tau, A = case["processing"], m.c0
    keys = published["support"]["keys"]
    groups = dict(q=q, order=c, free=inv, physical=inv+t["held"], delivery=t["due"],
                  earmarked=(1-tau)*t["held"], client=tau*t["held"], one=t["one"],
                  two=t["two"], kept=t["old"], due_now=t["ordinary"], new=t["born"])
    err = max(maxabs(coeff[:, keys.index(k)]-v) for k, v in groups.items())
    require(err < 1e-10, "Recomputed policy loadings")
    held = vintage(case, A.commitment, A.commitment, A.commitment, m.loss)["held"]
    spans = {k: ratio_range(A.inventory+r*held, inv+r*t["held"], A.q, q)
             for k, r in [("all", 1.), ("seller", 1-tau)]}
    spans["order"] = ratio_range(A.commitment, c, A.q, q)
    spans["free"] = ratio_range(A.inventory, inv, A.q, q)
    for name, value, ir in [("free", A.inventory, inv), ("q", A.q, q), ("order", A.commitment, c)]:
        close(published["support"]["lower"][name], value-abs(ir).sum(), 1e-10)
        close(published["support"]["upper"][name], value+abs(ir).sum(), 1e-10)
    limits = {}
    if published["support"]["minimum"] > 0:
        qlo, qhi = growth(A.q, q)
        for k, weight in (("all", 1.), ("seller", 1-tau)):
            low, high = growth(A.inventory+weight*held, inv+weight*t["held"])
            require(low > 0 and qlo > 0, "Positive ratio")
            # Relax the common signs across S and Q, but not across adjacent dates.
            limits[k] = dict(up=high/qlo, reverse=qhi/low, stock=[low, high], output=[qlo, qhi])
    return err, spans, limits


def policies(folder, rules):
    saved = read(rules/"rules.json")
    check_hashes(saved, RULES)
    baseline = bc.validate(read(bc.OUT))
    require(digest(folder/"两月备货/audit.json") == digest(bc.OUT, True), "Solver snapshot")
    limit = csv.field_size_limit(2**21)
    try:
        source = rows(folder/"两月备货/loadings.csv", baseline["local_sha256"]["loadings.csv"])
    finally:
        csv.field_size_limit(limit)
    checks = []
    for j, (sol, co, ref) in enumerate(zip(saved["cases"], source, baseline["cases"], strict=True)):
        require(j == sol["id"] == int(co["id"]) == ref["id"] and sol["case"] == ref["case"], "Rule id")
        m = bc.Custody(**sol["case"])
        err, spans, limits = impulse(m, sol, np.array(json.loads(co["impulse"])), ref)
        anchor, live = rule_checks(sol["case"], sol)
        checks.append(dict(id=j, impulse=err, anchor=anchor, full=live, spans=spans, changes=limits,
                           supported=ref["support"]["minimum"] > 0))
    return checks


def independent_calendars(base, folder):
    ref = list(cm.panels(base, folder/"库存口径/正式"))
    home = base/"第一阶段_产业依据与方程检验/研究复核"
    wk = {date.fromisoformat(r["date"]): float(r["smelter_t"]) for r in intake(home, "lc_inventory.csv")}
    mo = {r["month"]: r for r in intake(home, "monthly_context.csv")}
    labels = months("2023-07", "2025-09")
    q = np.array([float(mo[m]["lc_output_t"]) for m in labels])
    ends = [date.fromisoformat("%s-%02d" % (m, monthrange(*map(int, m.split("-")))[1])) for m in labels]
    # Earliest date wins a tie. No forecast timing inference for the nearest-date calendar.
    before = [max(d for d in wk if d <= day) for day in ends]
    near = [min(wk, key=lambda d: (abs((d-day).days), d)) for day in ends]
    require([mo[m]["inventory_on"] for m in labels] == [v.isoformat() for v in before],
            "Context inventory months")
    inventory = rows(folder/"库存口径/正式/monthly.csv", read(cm.pc.OUT)["local_sha256"]["monthly.csv"])
    series = cm.pc.volumes.archive(base/"生产决策_20261220/Mysteel")[1:]
    stock_labels = read(cm.pc.REF)["monthly"]
    require(months("2024-05", "2025-09") == [v["month"] for v in inventory] ==
            [v["month"] for v in series], "Different archive")
    changed = [v for v in inventory if stock_labels[v["month"]]["label"] == "冶炼厂家"]
    require([v["month"] for v in changed] == months("2025-02", "2025-09"), "Renamed series")
    for cal, ms, qty, half, stock in ref:
        if cal.startswith("weekly"):
            stamps = before if cal == "weekly_last" else near
            require(ms == labels and len(set(stamps)) == 27 and all(
                abs((d-day).days) <= 10 for d, day in zip(stamps, ends, strict=True)), cal)
            close(maxabs(qty-q, half, stock-[wk[d] for d in stamps]), 0.)
        else:
            panel = inventory if cal == "monthly" else changed
            require(ms == [v["month"] for v in panel], cal)
            close(maxabs(qty-[float(u["actual_t"]) for u in series if u["month"] in ms],
                         half-[float(u["actual_half_t"]) for u in series if u["month"] in ms],
                         stock-[float(u["text"]) for u in panel]), 0.)
    return ref, dict(different=sum(a != b for a, b in zip(before, near)),
                     post_month=sum(a > b for a, b in zip(near, ends)))


def cap(sol):
    lower, upper = sol["support"]["lower"], sol["support"]["upper"]
    return (max(0., upper["free"])/lower["q"] if sol["interior"] else 0.,
            upper["order"]/lower["q"])


def eligibility(case, t, q, flex, inherited, a, share):
    tau = case["processing"]
    on_time = flex+t["ordinary"]
    priority = share*on_time-a*inherited
    basic = on_time*(1-share)-tau*t["ordinary"]
    # New earmarked items and processing of both types require fresh output.
    remainder = q-tau*t["ordinary"]-t["one"]-t["two"]
    return priority, basic, remainder


def opt(sol, panel, title, method, active=True):
    """Independently eliminate Q via physical turnover, retaining flexible use.

    'coverage' releases both order and free caps. A positive lower bound on
    its one-sided shortfall independently excludes exact coverage.
    """
    case = sol["case"]
    _, _, quantity, half, stocks = panel
    scale = float(np.median(quantity))
    n = len(stocks)
    qmin, qmax, s = (quantity-half)/scale, (quantity+half)/scale, stocks/scale
    # Columns: free[-1 ... n-1], flexible[0 ... n-1], C[-2 ... n-1], criterion
    m = np.eye(3*n+4)
    old, free = m[:n], m[1:n+1]
    flex = m[n+1:2*n+1]
    c, d = m[2*n+1:-1], m[-1]
    t = vintage(case, c[:-2], c[1:-1], c[2:], .99)
    q = flex+t["due"]+free+t["held"]-.99*(old+t["initial"])
    gap, basic, remain = eligibility(case, t, q, flex, old, .99, .25)
    obs = free+(1. if title == "all" else 1-case["processing"])*t["held"]
    lower, order = cap(sol)
    lhs, rhs = [q, -q, -basic, -remain, obs], [qmax, -qmin, np.zeros(n), np.zeros(n), s]
    if active:
        lhs.append(-gap)
        rhs.append(np.zeros(n))
    lhs.append(-obs if method == "free" else -obs-np.outer(s, d))
    rhs.append(-s)
    if method != "coverage":
        lhs.append(free-(np.outer(qmax, d) if method == "free" else lower*q))
        rhs.append(np.zeros(n))
    if method == "bounded":
        lhs.append(c[2:]-order*q)
        rhs.append(np.zeros(n))
    g, b = np.vstack(lhs), np.concatenate(rhs)
    retries = []
    for algorithm, pre in [("highs-ipm", True), ("highs-ds", False), ("highs-ds", True)]:
        lp = linprog(d, g, b, bounds=(0., None), method=algorithm,
                     options=dict(presolve=pre, primal_feasibility_tolerance=1e-9,
                                  dual_feasibility_tolerance=1e-9, ipm_optimality_tolerance=1e-10))
        err = None
        if lp.success:
            mu = -lp.ineqlin.marginals
            err = float(max(max(g@lp.x-b), -min(lp.x), abs(d@lp.x+b@mu),
                            -min(d+g.T@mu), -min(mu), 0.))
            if err < (1e-9 if algorithm == "highs-ipm" else 1e-7):
                return float(lp.fun), err, retries
        retries.append(dict(method=method, active=active, algorithm=algorithm,
                            presolve=pre, status=int(lp.status), error=err))
    raise ValueError(f"{method} {title} {retries}")


def strict_supply(case, panel, title):
    """Demonstrate the exact calendar need not fail when the rush branch is relaxed.

    Constant *positive* orders predate the first stock date and continue
    through the last sample order. Nonnegative, unbounded free holdings.
    """
    _, _, q, rounding, y = panel
    q = q-rounding
    c = np.full(len(q), .01*min(q))
    t = vintage(case, c, c, c, .99)
    reported = 1. if title == "all" else 1-case["processing"]
    free = y-reported*t["held"]
    opening = np.r_[0., free[:-1]]
    flex = q+.99*(opening+t["initial"])-t["due"]-free-t["held"]
    gap, basic, remain = eligibility(case, t, q, flex, opening, .99, .25)
    require(maxabs(flex+t["born"]-q-.99*opening+free) < 1e-7, "Cash and physical")
    return dict(interior=float(min(min(v/q) for v in (free, flex, basic, remain, c))),
                slack_rush_months=int(sum(gap < 0)))


def witness_error(series, panel, sol, title, method, objective):
    """Reconstruct the opening orders omitted from the monthly witness file."""
    case = sol["case"]
    _, dates, qty, err, stocks = panel
    require([r["month"] for r in series] == dates, "Witness calendar")
    def col(k):
        return np.array([float(r[k]) for r in series])
    t = {k: col(k) for k in ("one", "two", "old", "ordinary")}
    c, q, free, flex = [col(k) for k in ("c", "q", "free", "flex")]
    l, r, e = case["second"], case["early_second"], case["advance"]
    if r:
        c1 = t["old"][0]*.99/(l*r)
    else:
        c1 = (t["ordinary"][1]/(1-e)-(1-l)*c[0])/l
    c2 = 0. if r == 1. else (t["ordinary"][0]/(1-e)-(1-l)*c1)/(l*(1-r))
    orders = np.r_[c2, c1, c]
    u = vintage(case, orders[:-2], orders[1:-1], c, .99)
    prev = np.r_[(flex[0]+u["born"][0]+free[0]-q[0])/.99, free[:-1]]
    gap, basic, remain = eligibility(case, u, q, flex, prev, .99, .25)
    own = 1. if title == "all" else 1-case["processing"]
    obs = free+own*u["held"]
    max_free, max_c = cap(sol)
    upper = objective*(qty+err) if method == "free" else max_free*q
    missing = stocks-obs
    obj = max(free/(qty+err)) if method == "free" else max(missing/stocks)
    error = max(0., -min(orders), -min(prev), -min(free), -min(flex),
                -min(gap), -min(basic), -min(remain), max(free-upper),
                max(c-max_c*q) if method == "bounded" else 0.,
                max(abs(q-qty)-err), -min(missing), max(missing) if method == "free" else 0.,
                maxabs(col("reported")-stocks, obs-col("stock"),
                       q+.99*(prev+u["initial"])-flex-u["due"]-free-u["held"],
                       *(t[k]-u[k] for k in t)))
    return max(float(error/np.median(qty)), float(abs(obj-objective)))


def solve_block(sol, panel, title, reported, cases):
    gaps = []
    checks, retries = {}, []
    witness = []
    differences = []
    for key in METHODS:
        saved = reported[key]
        unknown = saved["status"] == "infeasible"
        label = "coverage" if unknown else key
        trial, proof, retry = opt(sol, panel, title, label)
        relaxed, proof2, retry2 = opt(sol, panel, title, key, active=False)
        retries += retry+retry2
        gaps += [proof, proof2]
        if unknown:
            require(key == "free" and trial > 1e-7 and key not in cases, "Soft contradiction")
        else:
            close(trial, saved["value"], 1e-7)
            require(relaxed <= trial+1e-7, "Adding a restriction cannot reduce a minimum")
            check = witness_error(cases[key], panel, sol, title, key, trial)
            require(check < 1e-7, f"Witness {sol['id']} {panel[0]} {title} {key} {check}")
            witness.append(check)
            differences.append(abs(trial-saved["value"]))
        checks[key] = dict(active=None if unknown else trial, inactive_allowed=relaxed,
                           contradiction=trial if unknown else None)
    trial = strict_supply(sol["case"], panel, title)
    require(trial["interior"] > 0 and trial["slack_rush_months"] > 0, "Positive counterexample")
    return dict(id=sol["id"], panel=panel[0], title=title, **checks,
                response=trial, error=max(gaps), difference=max(differences), witness=max(witness), retries=retries)


def comparisons(base, folder):
    measures = cm.validate(read(cm.OUT))
    model = bc.validate(read(bc.OUT))
    require(digest(folder/"两月数量账/audit.json") == digest(cm.OUT, True), "Optimization scope")
    sample, shifted = independent_calendars(base, folder)
    actual = rows(folder/"两月数量账/witness.csv", measures["local_sha256"]["witness.csv"])
    lookup = {}
    for t in actual:
        key = (int(t["id"]), t["panel"], t["title"])
        lookup.setdefault(key, {}).setdefault(t["method"], []).append(t)
    checks = []
    for sol, row in zip(model["cases"], measures["cases"], strict=True):
        for p in sample:
            for title in TITLES:
                key = (sol["id"], p[0], title)
                checks.append(solve_block(sol, p, title, row[p[0]][title], lookup.pop(key)))
    require(not lookup, "Unreviewed witnesses")
    return checks, sample, shifted, len(actual)


def pool_bounds(supported):
    """Permit fixed mixtures of supported firms, shares of client material and independent shocks."""
    cells = [u["changes"][title] for u in supported for title in TITLES]
    up = max(c["stock"][1] for c in cells)/min(c["output"][0] for c in cells)
    reverse = max(c["output"][1] for c in cells)/min(c["stock"][0] for c in cells)
    return up, reverse


def pressure(lo, hi, sample, supported, title):
    """Favorable rounding, with constant unknown units for S and Q.

    Use adjacent dates only when both endpoints belong to the designated
    subset, never chain through a dropped month.
    """
    keep = np.asarray(sample, dtype=bool)
    adjacent = keep[1:] & keep[:-1]
    require(np.all((hi >= lo) & (lo > 0)) and adjacent.any(), "Data range")
    hi_min, lo_peak = min(hi[keep]), max(lo[keep])
    up, reverse = (lo[1:]/hi[:-1])[adjacent], (lo[:-1]/hi[1:])[adjacent]
    ceiling = max(sol["spans"][title][1] for sol in supported)
    top = max(sol["changes"][title]["up"] for sol in supported)
    back = max(sol["changes"][title]["reverse"] for sol in supported)
    possible, pressure_by_case = [], []
    for sol in supported:
        l, u = sol["spans"][title]
        moves = sol["changes"][title]
        if l/hi_min <= u/lo_peak:
            possible.append(sol["id"])
        # One fixed candidate and multiplicative units, favorable error at both endpoints.
        pressure_by_case.append(max(1., (l/hi_min)/(u/lo_peak), max(up)/moves["up"],
                                    max(reverse)/moves["reverse"]))
    factor = min(pressure_by_case)
    pu, pr = pool_bounds(supported)
    relaxed = max(1., max(up)/pu, max(reverse)/pr)
    return dict(pool_excess=int(sum((up > pu) | (reverse > pr))),
                pool_ratio_error=float((relaxed-1)/(relaxed+1)),
                months=int(keep.sum()), pairs=int(adjacent.sum()),
                outside=int(sum(lo[keep] > ceiling)), minimum=float(min(lo[keep])),
                peak_unexplained=float(max(0., 1-ceiling/lo_peak)),
                observed_up=float(max(up)), observed_reverse=float(max(reverse)),
                observed_spread=float(lo_peak/hi_min), scale_candidates=possible,
                excessive_moves=int(sum((up > top) | (reverse > back))),
                pressure=float(factor), ratio_error=float((factor-1)/(factor+1)),
                separate_error=float((np.sqrt(factor)-1)/(np.sqrt(factor)+1)))


def sensitivities(base, folder, panels, policies):
    supported = [sol for sol in policies if sol["supported"]]
    home = base/"第一阶段_产业依据与方程检验/研究复核"
    wk = {r["date"]: float(r["smelter_t"]) for r in intake(home, "lc_inventory.csv")}
    source = read(cm.pc.OUT)
    inventory = rows(folder/"库存口径/正式/monthly.csv", source["local_sha256"]["monthly.csv"])
    exclude = {r["month"] for r in inventory if r["announced_change"] == "True"}
    conflict = set(source["charts"][1]["smallest"][0])
    tests = {}

    def check(name, q, half, minimum, maximum, sample):
        # Add a half-ton allowance on both series even where Q already has an interval.
        low = (minimum-.5)/(q+half+.5)
        high = (maximum+.5)/(q-half-.5)
        tests[name] = {t: pressure(low, high, sample, supported, t) for t in TITLES}

    for name, stamps, q, half, s in panels:
        check(name, q, half, s, s, [True]*len(s))
        if name == "weekly_last":
            daily = [[v for k, v in wk.items() if k[:7] == m] for m in stamps]
            check("any_week", q, half, np.array(list(map(min, daily))),
                  np.array(list(map(max, daily))), [True]*len(s))
        if name in ("monthly", "renamed"):
            check(name+"_stable", q, half, s, s, [m not in exclude | conflict for m in stamps])
    return tests


def validate(v):
    """Portable consistency only. This does not read the licensed files."""
    check_hashes(v, FILES)
    model = bc.validate(read(bc.OUT))["cases"]
    claimed = cm.validate(read(cm.OUT))["cases"]
    require(v["dates"] == dict(different=8, post_month=8) and len(model) == 45, "Calendar")
    accepted = []
    for sol, raw in zip(v["rules"], model, strict=True):
        require(sol["id"] == raw["id"] and sol["supported"] == (raw["support"]["minimum"] > 0)
                and 0 <= sol["impulse"] < 1e-10, "Rule scope")
        for key in ("full", "anchor"):
            test = sol[key]
            require(all(0 <= test[k] < 1e-10 for k in ("stock", "cash", "transit", "eliminated", "direct")),
                    "Ledger identity")
        require(sol["anchor"]["order_residual"] < 1e-10, "Anchor")
        ratio = raw["case"]["early_second"]*raw["case"]["second"]
        require((sol["full"]["missed_storage"] > 0) == (ratio > 0), "Carrying charge")
        if sol["supported"]:
            accepted.append(sol)
            for t in TITLES:
                lo, hi = sol["spans"][t]
                item = sol["changes"][t]
                require(0 < lo <= hi and item["up"] >= 1 and item["reverse"] >= 1, "Range")
                close(item["up"], item["stock"][1]/item["output"][0])
                close(item["reverse"], item["output"][1]/item["stock"][0])
        else:
            require(not sol["changes"], "Uncertified range")
    pu, pr = pool_bounds(accepted)
    require(len(accepted) == 16 and len(v["checks"]) == 360, "Incomplete design")
    templates = set(CALENDARS) | {"any_week", "monthly_stable", "renamed_stable"}
    require(templates == set(v["sensitivities"]), "Missing sensitivity")
    for name, scenario in v["sensitivities"].items():
        for t in TITLES:
            row = scenario[t]
            factor = row["pressure"]
            require(0 <= row["pool_excess"] <= row["excessive_moves"] <= row["pairs"] < row["months"]
                    and 0 <= row["outside"] <= row["months"]
                    and 0 <= row["peak_unexplained"] <= 1 and factor >= 1, name)
            close(row["ratio_error"], (factor-1)/(factor+1))
            close(row["separate_error"], (np.sqrt(factor)-1)/(np.sqrt(factor)+1))
            relaxed = max(1., row["observed_up"]/pu, row["observed_reverse"]/pr)
            close(row["pool_ratio_error"], (relaxed-1)/(relaxed+1))
    n, bad, keys = 0, 0, set()
    for row in v["checks"]:
        key = i, cal, title = row["id"], row["panel"], row["title"]
        require(key not in keys and i in range(45) and cal in CALENDARS and title in TITLES,
                "Duplicate or unknown group")
        keys.add(key)
        require(all(0 <= row[k] < 1e-7 for k in ("error", "difference", "witness")), "Dual or path")
        require(row["response"]["interior"] > 0 and row["response"]["slack_rush_months"] > 0,
                "Counterexample")
        for method in METHODS:
            item, src = row[method], claimed[i][cal][title][method]
            val = item["active"]
            require(item["inactive_allowed"] >= -1e-7, "Negative solution")
            if src["status"] == "infeasible":
                bad += 1
                require(method == "free" and val is None and item["contradiction"] > 1e-7, "Contradiction")
            else:
                n += v["sensitivities"][cal][title]["months"]
                close(val, src["value"], 1e-7)
                require(item["inactive_allowed"] <= val+1e-7 and item["contradiction"] is None,
                        "Relaxation")
    require(bad == 250 and n == v["witnesses"] == 15769, "Count")
    return v


def run(base, rules, output):
    private_directory(output)
    folder = base/"排产时点_20261220"
    sig = fingerprints(FILES)
    source = digest(rules/"rules.json")
    results = policies(folder, rules)
    checks, sample, shift, n = comparisons(base, folder)
    extra = sensitivities(base, folder, sample, results)
    require(digest(rules/"rules.json") == source, "Rule file changed")
    report = validate(dict(sha256_lf=sig, rules_sha256=source, dates=shift, witnesses=n, rules=results,
                           sensitivities=extra, checks=checks))
    panel_rows = [dict(panel=lab, month=month, output=float(v), rounding=float(h), stock=float(y))
                  for lab, stamps, q, half, stock in sample
                  for month, v, h, y in zip(stamps, q, half, stock, strict=True)]
    return finish(output, report, {"aligned.csv": panel_rows})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "rules", "out"):
        cli.add_argument("--"+name, type=Path)
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    if args.base or args.out:
        require(args.base and args.rules and args.out, "Supply base, rules and output directories")
        result = run(args.base, args.rules, args.out)
        if args.publish:
            write_json(OUT, result)
    elif args.rules:
        require(not args.publish, "Private rule regeneration")
        save_rules(args.rules)
        raise SystemExit(0)
    else:
        require(not args.publish, "Recompute to publish")
        result = validate(read(OUT))
    print("Rules, cells, witnesses:", len(result["rules"]), 3*len(result["checks"]), result["witnesses"])
    print("Pool bounds:", pool_bounds([u for u in result["rules"] if u["supported"]]))
    for label, conditions in result["sensitivities"].items():
        a = conditions["all"]
        print(label, a["pool_excess"], a["pairs"], a["ratio_error"], a["pool_ratio_error"])
