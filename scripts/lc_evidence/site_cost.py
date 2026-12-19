"""5A. Compare two construction-service hypotheses with E07, outside the model.

Deterministic KKT anchors and finite deviations by an individual price-taking
producer only. No model, calibration, policy, or input file is modified.
"""
import json
from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares

from model.dsge.economy import budgets
from model.dsge.parameters import Parameters
from model.dsge.residuals import evaluate
from model.dsge.state import Branch, effective_capacity, next_state, state_vector
from model.dsge.steady_state import _candidate

from . import gestation
from .record import HERE, ROOT, VERIFY, audit, close, digest, months, read, require

PARENT = VERIFY / "lc_evidence_wealth_20261217.json"
LEDGER = ROOT / "model/calibration/parameter_ledger_20261204.json"
FILES = [HERE / "site_cost.py", PARENT, LEDGER, ROOT / "docs/10_recent_literature.md",
         ROOT / "docs/13_parameter_evidence.md", *gestation.FILES]
RULES = ("E07", "equal_margin", "even_work")
DESIGN = ((96, .01), (48, .01), (144, .01), (96, .005), (96, .02))


def shares(lag, rule):
    """Work allocation per start, then per outstanding cohort (not cash flows)."""
    require(rule in RULES and lag >= 1, "Unknown work profile")
    if lag == 1:
        return 1., 0.
    return (.5, .5/(lag-1)) if rule == "equal_margin" else (1/lag, 1/lag)


def extra(p, rule, j, backlog):
    """Congestion in final goods and derivatives w.r.t. J and EACH inherited B."""
    w, m = p.congestion, p.construction_lag - 1
    a, b = shares(m+1, rule)
    if rule == "E07":
        return w*j*backlog, w*backlog, w*j
    work = a*j + b*backlog
    return w*m*work**2, 2*w*m*work*a, 2*w*m*work*b


def stationary(p, rule):
    """Solve each candidate separately. _candidate supplies the common static block.

    At any constant J all rules have exactly the same outlay, so that the four
    consumption entries and the remaining static equations can be used as is.
    """
    p = replace(p.validate(), shock_scales=(0.,)*4)
    lag, beta = p.construction_lag, p.beta
    future = sum(beta**h for h in range(1, lag))

    def system(x):
        s, c, reduced = _candidate(x, p)
        j = c.investment
        cost, direct, queue = extra(p, rule, j, s.construction.sum())
        old, _, _ = extra(p, "E07", j, s.construction.sum())
        close(cost, old, 1e-13)
        u0 = c.wz[0] if p.ramp_length else c.wm
        reduced[2] = p.pj_bar + p.chi_j*j + direct + queue*future - beta**lag*u0
        return s, c, reduced, direct, queue, u0, cost-old

    sol = least_squares(lambda x: system(x)[2], np.log([1.35, .55, .22, .021]),
                        bounds=(-12., 8.), max_nfev=1000, xtol=1e-13, ftol=1e-13, gtol=1e-13)
    s, c, reduced, direct, queue, u0, change = system(sol.x)
    require(sol.success and max(abs(reduced)) < 1e-11, "Reduced anchor")
    j = c.investment
    for h in range(lag-1):
        c.wb[h] = beta*(u0 if h == 0 else c.wb[h-1]) - queue
    base = evaluate(s, c, [Branch(1., np.zeros(4), s, c)], p)
    require(not base["domain_errors"] and j > 0, "Stationary domain")
    # Keep the original evaluation intact. Explicitly audit the proposed changes.
    r = dict(base["residuals"])
    for h, wb in enumerate(c.wb):
        r[f"E15.construction_envelope_{h}"] = wb + queue - beta*(u0 if h == 0 else c.wb[h-1])
    gap = p.pj_bar + p.chi_j*j + direct - beta*(c.wb[-1] if lag > 1 else u0)
    close(gap, reduced[2], 1e-12)
    r["E16.investment.dual_violation"] = min(gap, 0.)
    r["E16.investment.complementarity"] = j*gap
    r["E33.budget_I"] += change
    r["E38.final_resources_redundant_audit"] -= change
    require(r.keys() == base["residuals"].keys(), "Check equation names")
    raw = max(abs(v) for v in r.values())
    require(raw <= 1e-8 and np.isfinite(list(r.values())).all(), "Candidate KKT")
    if rule in ("E07", "equal_margin"):
        require(base["passed"], "Original equations at matched stationary solution")
    k = effective_capacity(s, p)
    cost = extra(p, rule, j, s.construction.sum())[0]
    old_slope = p.chi_j + p.congestion*(lag-1+future)
    slope = p.chi_j + (direct + queue*future)/j
    rent = p.alpha_q*p.nu_q/(p.nu_q+1)*(c.q/k)**(p.nu_q+1)
    close(p.pj_bar + slope*j, beta**lag*gestation.service(p, beta)*rent, 1e-11)
    return p, s, c, dict(rule=rule, L=lag, R=p.ramp_length, delta=p.depreciation,
                         J=j, K=k, Q=c.q, P=c.spot, c_I=c.consumption[1],
                         CJ_linear=p.pj_bar*j, CJ_quad=p.chi_j*j*j/2, CJ_overlap=cost,
                         mc_start=p.pj_bar+p.chi_j*j+direct, mc_future=queue*future,
                         mc_total=p.pj_bar+slope*j, mc_change_at_same_J=(slope-old_slope)*j,
                         residual=raw, original_residual_here=base["max_abs_residual"])


def direction(p, n):
    """Same frequency and terminal projection as gestation.direction at any n."""
    if n == gestation.N:
        return gestation.direction(p)[0]
    t = np.arange(n)
    x = np.sin(4.5*t/(p.construction_lag-.5)) * np.sin(np.pi*t/(n-1))
    tail = ((1-p.depreciation)*np.sqrt(p.beta))**(n-1-t)
    x -= tail * ((tail @ x)/(tail @ tail))
    return x / np.linalg.norm(x) / p.beta**(t/2)


def deviation(p, s, c, rule, n, fraction):
    """Explicit paired levels for E33 and a separate analytic check of the gain.

    At fixed prices, solve the producer bond recursion by discounted cumsum.
    Close the last budget with consumption. All other choices of this owner,
    including futures and inventory, remain fixed. No equilibrium re-clearing.
    """
    lag, r, j0 = p.construction_lag, p.ramp_length, c.investment
    length = n + lag + r + 1
    t = np.arange(length)
    disc, survival = p.beta**t, 1-p.depreciation
    k0 = effective_capacity(s, p)
    u = c.q/k0
    shift = direction(p, n)
    step = fraction*j0/max(abs(shift))
    dj = np.pad(shift, (0, length-n))
    close(disc @ dj**2, 1., 1e-12)
    dx = np.convolve(dj, np.r_[0., np.ones(lag-1)])[:length]
    weights = np.ones(length-lag)
    weights[:r] = p.ramp_weights
    dk = np.convolve(shift, np.r_[np.zeros(lag), weights*survival**np.arange(length-lag)])[:length]
    mature_end = (shift @ survival**np.arange(n-1, -1, -1)) * survival**(r+2)
    # The last perturbation matures at n-1+L+R. No shifted construction or ramp
    # cohort remains at the check date. Lagged production is checked separately.
    require(n-1+lag+r < length-1 and np.max(abs(dx[-2:])) == 0, "Remaining pipeline")
    service_hessian = 2 * float(disc @ extra(p, rule, dj, dx)[0])
    adjustment = p.adjustment_q*u*u*gestation.adjustment(p, shift, p.ramp_weights)
    curvature = p.chi_j + service_hessian + adjustment
    predicted = -.5*step**2 * curvature
    sign = np.array([step, -step])[:, None]
    k, j = k0 + sign*dk, j0 + sign*dj
    q = u*k
    backlog = s.construction.sum() + sign*dx
    cq = p.m_bar*q + p.alpha_q/(p.nu_q+1)*q**(p.nu_q+1)/k**p.nu_q
    cq += p.adjustment_q/2*np.diff(q, axis=1, prepend=c.q)**2
    cj = p.pj_bar*j + p.chi_j/2*j**2 + extra(p, rule, j, backlog)[0]
    debt = s.bonds[1]
    cash = c.spot*q - c.wage*q/p.al - cq - cj - c.consumption[1] + (1-p.beta)*debt
    pv = np.cumsum(cash*disc, axis=1)
    bonds = debt + pv/(p.beta*disc)
    bonds[:, -1] = debt
    consumption = np.full_like(q, c.consumption[1])
    consumption[:, -1] += pv[:, -1]/disc[-1]
    budget = consumption + p.beta*bonds - np.column_stack([np.full(2, debt), bonds[:, :-1]])
    budget += c.wage*q/p.al + cq + cj - c.spot*q
    gains = disc[-1]*(consumption[:, -1]-c.consumption[1])
    terminal = max(abs(mature_end*step), max(abs(q[:, -1]-s.q_prev)), max(abs(bonds[:, -1]-debt)))
    errors = np.max(abs(budget))
    slack = np.min(bonds)-p.debt_floors[1]
    require(min(j.min(), q.min(), (k-q).min(), (k-s.commitment_prev).min(),
                consumption.min(), slack) > 0 and backlog.min() >= 0, "Finite deviation infeasible")
    require(terminal < 1e-12 and errors < 1e-12, "Restoration or budget")
    for gain in gains:
        close(gain, predicted, 2e-13)
    return dict(n=n, fraction=fraction, months=length, step=step,
                curvature_linear=0., curvature_own=p.chi_j, curvature_service=service_hessian,
                curvature_adjustment=adjustment, curvature=curvature, prediction=predicted,
                gain_plus=gains[0], gain_minus=gains[1], gain_error=max(abs(gains-predicted)),
                max_terminal=terminal, max_E33=errors, min_finance_slack=slack,
                min_consumption=consumption.min(), min_capacity_slack=(k-q).min())


def joint(p, s0, c0, rule, sign):
    """Independent state-by-state check, changing starts, utilization and inventory.

    At constant prices the net PV equals minus the sum of the start quadratic,
    the service quadratic, the perspective remainder, adjustment and carry.
    The cross product under E07 may be negative and has no convexity bound.
    """
    n = 36
    length = n+p.construction_lag+p.ramp_length+1
    t = np.arange(n)
    move = np.cos(1.7*t) + .3*np.sin(.225*t)
    tail = (1-p.depreciation)**(n-1-t)
    move -= tail * (move@tail)/(tail@tail)
    move *= sign*.01*c0.investment/max(abs(move))
    u = c0.q / effective_capacity(s0, p)
    phi = lambda z: p.alpha_q/(1+p.nu_q)*z**(1+p.nu_q)
    parts = np.zeros(5)
    state = s0
    worst = 0.
    slack = np.inf
    for h in range(length):
        k = effective_capacity(state, p)
        z = u*(1+sign*.001*np.sin(2*np.pi*h/n)) if h < n else u
        inv = .000005*c0.q*np.sin(np.pi*h/n)**2 if h < n else 0.
        dj = move[h] if h < n else 0.
        j = c0.investment + dj
        c = replace(c0, q=z*k, investment=j, inventory=inv,
                    consumption=c0.consumption.copy(), next_bonds=c0.next_bonds.copy())
        x = sum(state.construction)
        difference = extra(p, rule, j, x)[0] - extra(p, "E07", j, x)[0]
        gap = budgets(state, c, p)[1] + difference
        if h == length-1:
            c.consumption[1] -= gap
        else:
            c.next_bonds[1] -= c.gross_rate*gap
        slack = min(slack, c.next_bonds[1] - p.debt_floors[1])
        require(min(j, c.q, k-c.q, c.consumption[1], slack) > 0 and inv >= 0, "Joint feasibility")
        worst = max(worst, abs(budgets(state, c, p)[1]+difference))
        parts += p.beta**h * np.array([
            p.chi_j/2*dj**2, extra(p, rule, dj, x-sum(s0.construction))[0],
            k*(phi(z)-phi(u)-p.alpha_q*u**p.nu_q*(z-u)),
            p.adjustment_q/2*(c.q-state.q_prev)**2,
            ((1-p.beta*p.inventory_survival)*c.spot+p.storage_linear)*inv+p.storage_quadratic/2*inv**2,
        ])
        state = next_state(state, c, np.zeros(4), p)
    terminal = max(abs(state_vector(state)-state_vector(s0)))
    gain = (c.consumption[1]-c0.consumption[1])*p.beta**(length-1)
    require(worst < 1e-12 and terminal < 1e-12, "Joint budget or restoration")
    close(gain, -sum(parts), 2e-13)
    if rule != "E07":
        require(min(parts) >= -1e-14 and gain <= -parts[0]+2e-13, "Joint bound")
    return dict(sign=sign, months=length, gain=gain, own=parts[0], service=parts[1],
                utilization=parts[2], adjustment=parts[3], carry=parts[4],
                identity_error=abs(gain+sum(parts)), max_E33=worst, max_terminal=terminal,
                min_finance_slack=slack)


def scenarios():
    p = Parameters()
    for name, lag, ramp in (("synthetic", 3, p.ramp_weights), ("no_queue", 1, p.ramp_weights),
                            ("immediate", 1, ()), ("no_ramp", 3, ()), ("long_no_ramp", 17, ())):
        yield (dict(sample="control", line=name, extra_month=0, exit="synthetic", ramp="default"),
               replace(p, construction_lag=lag, ramp_weights=ramp))
    for label, lag, r, extra_month in gestation.cases():
        for exit_name, delta in gestation.EXIT.items():
            if not delta:  # No positive stationary replacement under zero exit.
                continue
            for ramp, power in (("linear", 1.), ("early", .5), ("late", 2.)):
                weights = tuple(((a+1)/(r+1))**power for a in range(r))
                yield (dict(sample="timing", line=label, extra_month=extra_month,
                            exit=exit_name, ramp=ramp),
                       replace(p, construction_lag=lag, depreciation=delta, ramp_weights=weights))


def comparison(records):
    def span(key):
        return [float(f(d[key] for d in records)) for f in (min, max)]

    return dict(pairs=len(records),
                both_gain=sum(int(min(d["gain_plus"], d["gain_minus"]) > 2e-13) for d in records),
                both_lose=sum(int(max(d["gain_plus"], d["gain_minus"]) < -2e-13) for d in records),
                curvature=span("curvature"), curvature_service=span("curvature_service"),
                curvature_adjustment=span("curvature_adjustment"),
                pv_gain=[float(min(min(d["gain_plus"], d["gain_minus"]) for d in records)),
                         float(max(max(d["gain_plus"], d["gain_minus"]) for d in records))])


def compare_progress(evidence, lags):
    """Strong *hypothetical* bridge to reported engineering progress.

    Each line receives a nonnegative project weight. Even the outer hull
    across individual lines must cover the reported engineering percentage
    if the same progress measure, start and end dates all apply. Delay one
    holds the first-use month fixed but omits March work. No anchor changes.
    """
    dates = ("2021-06", "2021-12", "2022-06", "2022-12")
    require([x["source"] for x in evidence["cip"]] ==
            ["YX_H121", "YX_AR21", "YX_H122", "YX_AR22"], "Engineering observations")
    for rule in RULES[1:]:
        for delay in (0, 1):
            for date, fact in zip(dates, evidence["cip"]):
                elapsed = len(months("2021-03", date))-delay
                percentages = []
                for lag in lags:
                    duration = lag-delay
                    a, b = shares(duration, rule)
                    percentages.append(100*(a + (min(duration, elapsed)-1)*b))
                observed = fact["engineering_progress_pct"]
                lower, upper = min(percentages), max(percentages)
                yield dict(rule=rule, delay=delay, month=date, source=fact["source"], page=fact["page"],
                           observed_pct=observed, lower_pct=lower, upper_pct=upper,
                           gap_pp=max(0., lower-observed, observed-upper))


def run():
    saved = read(PARENT)
    parent = saved["gestation"]
    require(digest(HERE / "gestation.py", lf=True) ==
            saved["sha256_lf"]["scripts/lc_evidence/gestation.py"], "Source version")
    evidence = read(audit("project_case"))
    params = {x["code_name"]: x for x in read(LEDGER)["parameters"]}
    for name in ("chi_j", "congestion"):
        require(params[name]["evidence_status"] == "needs_data", "Recheck cost evidence")
        close(params[name]["current_value"], getattr(Parameters(), name))
    require(not evidence["transfer_is_marginal_cost"] and not evidence["monthly_interpolation"],
            "Recheck investment series")
    rows, anchors, joint_rows, seen = [], [], [], set()
    for case, configured in scenarios():
        # All five controls and first linear-ramp synthetic-exit case per project L.
        check = case["sample"] == "control" or (case["ramp"] == "linear" and
                case["exit"] == "synthetic" and configured.construction_lag not in seen)
        if check and case["sample"] == "timing":
            seen.add(configured.construction_lag)
        for rule in RULES:
            p, s, c, details = stationary(configured, rule)
            if rule == "E07":
                reference = details
            record = dict(**case, **details, dJ=details["J"]-reference["J"],
                          dP=details["P"]-reference["P"],
                          dCJ=sum(details[k]-reference[k] for k in ("CJ_linear", "CJ_quad", "CJ_overlap")))
            if rule == "equal_margin":
                for key in ("J", "P", "Q", "K", "mc_total", "c_I", "CJ_overlap"):
                    close(details[key], reference[key], 1e-12)
            anchors.append(record)
            if check:
                for sign in (1, -1):
                    joint_rows.append(dict(**case, L=p.construction_lag, R=p.ramp_length,
                                           rule=rule, **joint(p, s, c, rule, sign)))
            for n, fraction in DESIGN:
                d = deviation(p, s, c, rule, n, fraction)
                rows.append(dict(**case, rule=rule, L=p.construction_lag, R=p.ramp_length,
                                 delta=p.depreciation, **d))

    primary = {r: [x for x in rows if x["rule"] == r and x["ramp"] == "linear"
                   and (x["n"], x["fraction"]) == DESIGN[0]] for r in RULES}
    old = comparison(primary["E07"])
    require(old["pairs"] == parent["project_cases"] and old["both_gain"] == parent["both_signs_better"],
            "Prior counterexample not reproduced")
    close(old["pv_gain"][0], parent["min_gain"], 2e-13)
    benchmark = [x for x in rows if x["line"] == "synthetic" and
                 (x["n"], x["fraction"]) == DESIGN[0]]
    close(benchmark[0]["gain_plus"], parent["benchmark"]["pv_gain_plus"], 2e-13)
    matched = [x for x in anchors if x["rule"] == "equal_margin"]
    even = [x for x in anchors if x["rule"] == "even_work" and x["ramp"] == "linear"]
    progress = list(compare_progress(evidence, sorted(seen)))
    summary = dict(
        version="5A-site-v1", parent_gestation="5fead81732cb671f441de72a8b3126ea28fbea45",
        scope="Deterministic synthetic KKT anchors and unilateral price-taking producer "
              "deviations. Public dates restrict scenarios only. Includes correlated "
              "timing cases, not independent observations. Matched opening weight 1/2 "
              "or even 1/L. No original equation, calibration or policy replaced.",
        evidence="Half-year construction-in-progress, transfer and progress do not measure "
                 "monthly staff workloads, cash disbursements or congestion derivatives.",
        engineering_progress_pct=[x["engineering_progress_pct"] for x in evidence["cip"]],
        progress_scope="Conditional hull only. If project progress equaled cumulative "
                       "crew service with March or April 2021 start, unchanged first-use dates "
                       "and nonnegative line weights. No cash-flow or demand inference.",
        dec21_hypothesis=[x for x in progress if x["month"] == "2021-12"],
        chi_J=Parameters().chi_j, omega_B=Parameters().congestion, beta=Parameters().beta,
        gain_resolution=2e-13, designs=list(map(list, DESIGN)), anchors=len(anchors), pairs=len(rows),
        original_96_linear={r: comparison(primary[r]) for r in RULES},
        benchmark_96={x["rule"]: float(x["gain_plus"]) for x in benchmark},
        timing_all={r: comparison([x for x in rows if x["rule"] == r and x["sample"] == "timing"])
                    for r in RULES},
        by_length={str(n): comparison([x for x in rows if x["rule"] == "E07" and
                                       x["ramp"] == "linear" and x["n"] == n and x["fraction"] == .01])
                   for n in (48, 96, 144)},
        limits={name: comparison([x for x in rows if x["line"] == name])
                for name in sorted({x["line"] for x in anchors if x["sample"] == "control"})},
        matched_max_abs_difference={k: float(max(abs(x[k]) for x in matched))
                                    for k in ("dJ", "dP", "dCJ", "mc_change_at_same_J")},
        even_linear={k: [float(f(x[k] for x in even)) for f in (min, max)]
                     for k in ("mc_change_at_same_J", "dJ", "dP", "original_residual_here")},
        max_stationary_audit=float(max(x["residual"] for x in anchors)),
        diagnostics={k: float(f(x[k] for x in rows)) for f, keys in
                     ((max, ("max_terminal", "max_E33", "gain_error")),
                      (min, ("min_finance_slack", "min_consumption", "min_capacity_slack"))) for k in keys},
        joint=dict(paths=len(joint_rows), timing_lags=sorted(seen),
                   profile="36 opening dates, projected cosine plus sine. Both signs, "
                           "vary utilization and carry inventory. Exact state transitions.",
                   max_identity_error=float(max(x["identity_error"] for x in joint_rows)),
                   max_E33=float(max(x["max_E33"] for x in joint_rows)),
                   max_terminal=float(max(x["max_terminal"] for x in joint_rows)),
                   min_finance_slack=float(min(x["min_finance_slack"] for x in joint_rows))),
        empirical_estimate=False, stochastic_solution=False, replaced_original=False)
    return summary, {"site_cost.csv": rows, "site_cost_anchors.csv": anchors,
                     "site_cost_joint.csv": joint_rows, "site_cost_progress.csv": progress}


if __name__ == "__main__":
    print(json.dumps(run()[0], indent=2, allow_nan=False))
