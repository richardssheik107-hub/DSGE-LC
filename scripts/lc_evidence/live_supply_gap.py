"""#402. Vertical price slices of the low-stock union, without solving or weighting again."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from . import live_activity as a, live_activity_audit as audit, live_plan as plan
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, mapped, private_directory,
                     read, require, rows, write_json)

DOC = ROOT/"references/lc_evidence_live_supply_gap_20261225.json"
require(digest(DOC, True) == "713b3c292ac5951866f6d102fef3aeabc857b08405ed8e1b559a3e90f31c387d",
        "Retrospective design changed")
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*audit.FILES, audit.OUT, *plan.FILES, plan.OUT, *a.old.FILES,
                           a.old.OUT, DOC, Path(__file__).resolve()]))
EPS, TOL, MIN = P["sign_tol"], P["certificate_tol"], P["minimum_aggregate_n"]
Q = P["quantities"]
COMP = ["sc_use", "sc_base", "rest_use", "rest_base"]
N = P["months"]


def chain(x, y):
    """Indices of lower convex chain. Keep only the bottom of each vertical stack."""
    order = np.lexsort((np.arange(len(x)), y, x))
    order = order[np.r_[True, np.diff(x[order]) != 0.]]
    stack = []
    xx, yy = x.tolist(), y.tolist()
    for k in order.tolist():
        while len(stack) >= 2:
            i, j = stack[-2:]
            if (xx[j]-xx[i])*(yy[k]-yy[i]) > (yy[j]-yy[i])*(xx[k]-xx[i]):
                break
            stack.pop()
        stack.append(k)
    return np.array(stack, dtype=int)


def support(x, y, p, side, indices):
    j = max(1, int(np.searchsorted(x[indices], p)))
    left, right = map(int, indices[j-1:j+1])
    w = float((p-x[left])/(x[right]-x[left]))
    require(0. <= w <= 1., "No price extrapolation")
    value = float((1-w)*y[left]+w*y[right])
    slope = (y[right]-y[left])/(x[right]-x[left])
    violation = float(np.max(side*(value+slope*(x-p)-y)))
    require(abs((1-w)*x[left]+w*x[right]-p) <= TOL and violation <= TOL,
            "Convex witness and all-atom supporting inequality")
    return dict(value=value, left=left, right=right, weight=w, error=max(0., violation))


def cuts(x, y, price):
    """Exact mixture at fixed price. A missing cut is not a zero gap."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    require(x.ndim == 1 and x.shape == y.shape and np.ptp(x) > 0. and
            np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(price).all(),
            "Finite nonconstant prices")
    lower, upper = chain(x, y), chain(x, -y)
    # Independent half-space representation with no supplied edge or orientation.
    planes = None
    i, j = lower[0], lower[-1]
    line = y[i]+(x-x[i])*(y[j]-y[i])/(x[j]-x[i])
    if np.max(abs(y-line)) > 1.e-13:
        planes = ConvexHull(np.column_stack([x, y])).equations
    result, errors = [], [0.]
    for p in price:
        if p < x.min() or p > x.max():
            result.append(None)
            continue
        lo, hi = support(x, y, p, 1, lower), support(x, y, p, -1, upper)
        require(lo["value"] <= hi["value"]+TOL, "Ordered slice")
        errors.extend([lo["error"], hi["error"]])
        if planes is not None:
            u, v, b = planes.T
            rhs = -u*p-b
            bounds = [np.max(rhs[v < 0]/v[v < 0]), np.min(rhs[v > 0]/v[v > 0])]
            errors.extend(np.abs(bounds-np.array([lo["value"], hi["value"]])).tolist())
        result.append((lo, hi))
    require(max(errors) <= TOL, "Facet intersections disagree")
    return result, max(errors), len(lower)+len(upper)


def gap(y, lo, hi):
    """Positive when the observed growth exceeds the upper endpoint."""
    if y > hi+EPS:
        return y-hi
    if y < lo-EPS:
        return y-lo
    return 0.


def side(z):
    return int(z > EPS)-int(z < -EPS)


def routes(q0, q1, u0, u1):
    """As in #393, rest rate is the log-mean-weighted within-rest contribution."""
    w = a.exposure(q0, q1)
    alt = audit.mean_shares(q0, q1)
    a.assert_same(w, alt)
    sub = a.exposure(q0[:, 1:], q1[:, 1:])
    g, r = np.log(q1/q0), np.log(u1/u0)
    change = w*r
    scale = w*(g-r)
    a.assert_same((change+scale).sum(1), np.log(q1.sum(1)/q0.sum(1)))
    return dict(sc_q=g[:, 0], rest_q=np.log(q1[:, 1:].sum(1)/q0[:, 1:].sum(1)),
                sc_rate=r[:, 0], rest_rate=(sub*r[:, 1:]).sum(1),
                sc_use=change[:, 0], sc_base=scale[:, 0],
                rest_use=change[:, 1:].sum(1), rest_base=scale[:, 1:].sum(1))


def gather(study, version):
    for name, sha in P["sources"].items():
        require(digest(VERIFY/f"lc_evidence_{name}_20261225.json", True) == sha, "Dependency "+name)
    check_hashes(read(a.OUT), a.FILES)
    check_hashes(read(audit.OUT), audit.FILES)
    panel = a.old.data.panel(study)
    trials, central, blocks = a.paths(study, version, panel)
    obs, lower, upper, shares, days, stamps, price = a.survey(study, version, panel)
    data = [dict(zip(a.FIELDS, v.T, strict=True)) for v in (obs, lower, upper)]
    q, u, w, dates, history = audit.measurements(study)
    a.assert_same(dates, days)
    a.assert_same(shares, w)
    for key in a.FIELDS:
        a.assert_same(data[0][key], history[key])
    for obj, error in zip(data, (0., -.005, .005), strict=True):
        obj.update(routes(q[:-1], q[1:], u[:-1]-error, u[1:]+error))
    prices = {}
    for label in P["labels"]:
        name, unit = label.split("_")
        source = np.array([z[name] for z in panel[2:]])
        divisor = np.array([z["cpi"] for z in panel[2:]]) if unit == "real" else 1.
        prices[label] = np.diff(np.log(source/divisor))
    a.assert_same(prices["spot_real"], price)
    live = study/"实据校核_20261225"
    settings = a.old.tree.sc.settings(study/"真实校准_20261225")
    sd = (a.old.news.filtered()["material_622"], read(a.old.tree.sc.cost.OUT)["settings"]["composite"]["sigma"])
    complete = []
    for trial in trials:
        profile = {"original": 0, "front": 1, "half": 3}[trial["profile"]]
        engine = a.old.tree
        m = (engine.alt.model(profile, settings).core if profile else
             engine.sc.model(engine.sc.CASES[6], settings).core)
        changed, predictions, filtered, zero = a.archive(live, trial, m, shares)
        mix = a.weights(filtered, blocks, "both", sd)
        a.replay_check(central, trial, "both", mix, predictions, zero)
        # Independent tonnage recovery using feed, toll production and unused line space.
        with np.load(a.domain(live, trial)/"solution.npz", allow_pickle=False) as f:
            left, right = (audit.recover(m, f["x"+k], f["v"+k]) for k in ("3", "4"))
        left = tuple(np.repeat(z, 8, axis=0) for z in left)
        d = audit.changes(left, right, shares)
        for j, k in enumerate(a.FIELDS):
            a.assert_same(d[k], changed[:, j])
        z = dict(zip(a.FIELDS, changed.T, strict=True))
        z.update(routes(left[0], right[0], left[0]/left[1], right[0]/right[1]))
        z["price"] = predictions[:, 0]
        complete.append(z)
    points = {k: np.concatenate([x[k] for x in complete]) for k in ["price", *Q, *COMP]}
    require(len(points["price"]) == 12*4096 and len(panel[3:]) == N, "All archived histories")
    for obj in (points, data[0]):
        a.assert_same(obj["q"], sum(obj[k] for k in COMP))
        a.assert_same(obj["sc_q"]-obj["rest_q"], obj["rel_q"])
        a.assert_same(obj["sc_rate"]-obj["rest_rate"], obj["rel_rate"])
    check_hashes(read(plan.OUT), plan.FILES)
    issues = rows(live/("排产"+version)/"issues.csv", read(plan.OUT)["local_sha256"]["issues.csv"])
    ledger = mapped(issues, "target")
    calendar = np.diff(np.log(days))
    timing = [issue(ledger[t], panel[j+2]["day"], panel[j+3]["day"], calendar[j],
                    data[0]["q"][j]) for j, t in enumerate(a.END)]
    return points, prices, data, calendar, timing, stamps


def issue(row, previous, day, calendar, primary):
    stamp, release = row["forecast"][:10], row["release"][:10]
    require(previous < day and day[:7] == row["target"] and stamp < release, "Publication dates")
    q0 = plan.q.logged(row["prior"], row["prior_half"])
    target = plan.q.logged(row["planned"], row["plan_half"])
    total = plan.q.logged(row["reported"], row["actual_half"])
    y, x, e = total-q0, target-q0, total-target
    v, bridge = x.mid-calendar, primary-y.mid
    require(abs(calendar+v+e.mid+bridge-primary) < TOL, "Plan to primary bridge")
    return dict(visible=int(stamp < day), same=int(stamp == day), old=int(stamp < previous),
                before_month=int(stamp[:7] < row["target"]), report_known=int(release < day),
                flags=row["flags"], stamp=stamp, release=release, date=day, prior_day=previous,
                planned=x.mid, plan_low=x.lo, plan_high=x.hi, pace=v, execution=e.mid,
                executed=y.mid, total_low=y.lo, total_high=y.hi, bridge=bridge)


def detail(points, price, data, calendar, timing, label):
    base, lower, upper = data
    table = [dict(label=label, month=m, price=price[i], day=calendar[i], **timing[i])
             for i, m in enumerate(a.END)]
    checks, hi_err = {}, 0.
    for name in Q:
        spans, error, vertices = cuts(points["price"], points[name], price)
        checks[name] = vertices
        hi_err = max(hi_err, error)
        for j, cut in enumerate(spans):
            row = table[j]
            y = base[name][j]
            lo, hi = lower[name][j], upper[name][j]
            require(lo <= y+TOL and hi >= y-TOL, "Observation interval")
            for k, val in zip(("actual", "min", "max"), (y, lo, hi), strict=True):
                row[name+"_"+k] = val
            row[name+"_margin"] = gap(y, points[name].min(), points[name].max())
            for key in ("low", "high"):
                for field in ("value", "left", "right", "weight"):
                    row[name+"_"+key+"_"+field] = None
            row[name+"_gap"] = row[name+"_robust"] = None
            if cut is None:
                continue
            for key, edge in zip(("low", "high"), cut, strict=True):
                for field in ("value", "left", "right", "weight"):
                    row[name+"_"+key+"_"+field] = edge[field]
            left, right = (b["value"] for b in cut)
            row[name+"_gap"] = gap(y, left, right)
            row[name+"_robust"] = lo-right if lo > right+EPS else hi-left if hi < left-EPS else 0.
    for j, row in enumerate(table):
        row["price_gap"] = gap(row["price"], points["price"].min(), points["price"].max())
        row["supported"] = int(row["q_gap"] is not None)
        keys = ["both_daily", "equal_month", "planned_gap", "executed_gap", "pace_gap",
                "executed_daily_gap", "plan_robust", "total_robust", "first", "lasting",
                "first_daily", "aligned_plan", "aligned_execution", "leave_abs",
                *["part_"+k for k in ["rate", "denom", *COMP]],
                *[k+"_"+s for k in ["rate", "denom", *COMP] for s in ("part_min", "part_max")]]
        row.update({k: None for k in keys})
        if not row["supported"]:
            continue
        l, r, d = row["q_low_value"], row["q_high_value"], row["day"]
        y = row["q_actual"]
        row["both_daily"] = gap(y-d, l-d, r-d)
        row["equal_month"] = gap(y-d, l, r)
        require(abs(row["both_daily"]-row["q_gap"]) < TOL, "Same calendar translation")
        row["planned_gap"] = gap(row["planned"], l, r)
        row["executed_gap"] = gap(row["executed"], l, r)
        row["pace_gap"] = gap(row["pace"], l, r)
        row["executed_daily_gap"] = gap(row["executed"]-d, l, r)
        for source in ("plan", "total"):
            row[source+"_robust"] = int(row[source+"_low"] > r+EPS or row[source+"_high"] < l-EPS)
        if row["q_gap"]:
            which = "high" if row["q_gap"] > 0 else "low"
            x1, x2, w = (row["q_"+which+"_"+k] for k in ("left", "right", "weight"))
            for k in ("rate", "denom", *COMP):
                model = (1.-w)*points[k][x1]+w*points[k][x2]
                row["part_"+k] = base[k][j]-model
                # Rates and their inferred denominators move in opposite directions.
                lo, hi = sorted((lower[k][j], upper[k][j]))
                require(lo-TOL <= base[k][j] <= hi+TOL, "Endpoint rounding")
                row[k+"_part_min"] = lo-model
                row[k+"_part_max"] = hi-model
            for names in (("rate", "denom"), COMP):
                require(abs(sum(row["part_"+k] for k in names)-row["q_gap"]) < TOL,
                        "Same-witness decomposition")
        for daily in (False, True):
            g, u, e = (("equal_month", "pace_gap", "executed_daily_gap") if daily else
                       ("q_gap", "planned_gap", "executed_gap"))
            if not row["visible"] or not row[g]:
                continue
            s = side(row[g])
            plan_same, total_same = side(row[u]) == s, side(row[e]) == s
            first = "plan" if plan_same else "execution" if total_same else "bridge"
            row["first_daily" if daily else "first"] = first
            if not daily:
                row["lasting"] = "plan" if plan_same and total_same else "execution" if total_same else "bridge"
                row["aligned_plan"] = s*row["pace"]
                row["aligned_execution"] = s*row["execution"]
    total = sum(abs(z["q_gap"]) for z in table if z["supported"])
    for z in table:
        if z["supported"]:
            z["leave_abs"] = total-abs(z["q_gap"])
    return table, checks, hi_err


def count(rows, rule):
    return sum(int(rule(x)) for x in rows)


def counts(rows, field, names):
    return {k: count(rows, lambda r: r[field] == k) for k in names}


def totals(rows, field):
    n = len(rows)
    above = count(rows, lambda r: r[field] > EPS)
    below = count(rows, lambda r: r[field] < -EPS)
    e = [abs(r[field]) for r in rows]
    return dict(n=n, above=above, below=below, misses=above+below,
                absolute=float(sum(e)) if above+below >= MIN else None,
                mae=float(sum(e)/n) if above+below >= MIN else None)


def timetable(rows, daily=False):
    z, u, e = (("equal_month", "pace_gap", "executed_daily_gap") if daily else
               ("q_gap", "planned_gap", "executed_gap"))
    failures = [r for r in rows if r[z]]
    names = ["plan", "execution", "bridge"]
    direct = [r for r in failures if side(r[u]) == side(r[z])]
    confirmed = [r for r in failures if side(r[e]) == side(r[z])]
    result = dict(n=len(rows), misses=len(failures), at_plan=totals(rows, u),
                  at_report=totals(rows, e), same_side_plan=len(direct), same_side_total=len(confirmed),
                  first=counts(failures, "first_daily" if daily else "first", names),
                  plan_direction=count(failures, lambda r: side(r["pace"]) == side(r[z])),
                  execution_direction=count(failures, lambda r: side(r["execution"]) == side(r[z])),
                  plan_larger=count(failures, lambda r: abs(r["pace"]) > abs(r["execution"])+EPS),
                  bridge_direction=count(failures, lambda r: side(r["bridge"]) == side(r[z])))
    if not daily:
        result.update(lasting=counts(failures, "lasting", names),
                      robust_plan=count(direct, lambda r: r["plan_robust"]),
                      robust_total=count(confirmed, lambda r: r["total_robust"]))
    return result


def attribution(failures):
    if len(failures) < MIN:
        return None
    def part(row, group):
        return side(row["q_gap"])*sum(row["part_"+k] for k in group)
    result = {}
    for k, group in dict(rate=["rate"], denom=["denom"], sc=COMP[:2], rest=COMP[2:],
                         **{k: [k] for k in COMP}).items():
        x = np.array([part(r, group) for r in failures])
        total = float(x.sum())
        result[k] = dict(aligned=total, same=int((x > EPS).sum()),
                         positive_omissions=int((total-x > EPS).sum()))
        if len(group) == 1:
            lower, upper = [], []
            for row in failures:
                lo, hi = sorted(side(row["q_gap"])*row[k+"_part_"+suffix] for suffix in ("min", "max"))
                lower.append(lo)
                upper.append(hi)
            result[k]["display_outer"] = [float(sum(lower)), float(sum(upper))]
    return result


def summarize(table):
    usable = [r for r in table if r["supported"]]
    misses = [r for r in usable if r["q_gap"]]
    visible = [r for r in usable if r["visible"]]
    clean = [r for r in visible if not r["flags"]]
    joint = [r for r in misses if not r["q_margin"]]
    channels = {}
    for k in Q:
        g = k+"_gap"
        channels[k] = dict(**totals(usable, g), robust=count(usable, lambda r: r[k+"_robust"] != 0.),
                           on_miss=count(misses, lambda r: r[g] != 0.),
                           same_side=count(misses, lambda r: side(r[g]) == side(r["q_gap"])),
                           on_fit=count(usable, lambda r: not r["q_gap"] and r[g] != 0.))
    reduced = [r for r in usable if r["equal_month"]]
    n = len(usable)
    calendar = dict(**totals(usable, "equal_month"), both_same=True,
                    removed=count(misses, lambda r: not r["equal_month"]),
                    introduced=count(reduced, lambda r: not r["q_gap"]),
                    smaller=count(usable, lambda r: abs(r["q_gap"])-abs(r["equal_month"]) > EPS))
    if len(misses) >= MIN:
        loss = sum(abs(r["q_gap"]) for r in usable)
        daily_loss = sum(abs(r["equal_month"]) for r in usable)
        calendar.update(omit_smaller=count(usable, lambda r: daily_loss-abs(r["equal_month"]) <
                                          r["leave_abs"]-EPS),
                        unchanged_primary=count(usable, lambda r: r["leave_abs"] > EPS))
        require(abs(loss-sum(abs(r["both_daily"]) for r in usable)) < TOL, "Day translation")
    return dict(n=N, supported=n, price_out=N-n, marginal_q=count(table, lambda r: bool(r["q_margin"])),
                both_marginal_out=count(table, lambda r: not r["supported"] and bool(r["q_margin"])),
                joint_out=N-n+len(misses), joint_only=len(joint), channels=channels, calendar=calendar,
                halves=[dict(supported=count(rows, lambda r: r["supported"]),
                             missed=count(rows, lambda r: r["supported"] and r["q_gap"] != 0.))
                        for rows in (table[:7], table[7:])],
                parts=attribution(misses), strict=timetable(visible), unflagged=timetable(clean),
                strict_daily=timetable(visible, True), unseen=n-len(visible),
                visible_conditional_misses=count(misses, lambda r: r["visible"]))


def run(study, version):
    points, prices, data, calendar, timing, stamps = gather(study, version)
    table, diagnostics, error, size = [], {}, 0., None
    original = None
    for label, p in prices.items():
        block, vertices, local = detail(points, p, data, calendar, timing, label)
        require(size is None or size == vertices, "Same full support")
        size = vertices
        error = max(error, local)
        table.extend(block)
        diagnostics[label] = summarize(block)
        signature = ["price" if not r["supported"] else side(r["q_gap"]) for r in block]
        if original is None:
            original = signature
        diagnostics[label]["same_as_main"] = sum(u == v for u, v in zip(original, signature, strict=True))
    clock = dict(n=len(timing), known=count(timing, lambda z: z["visible"]),
                 same=count(timing, lambda z: z["same"]), prior_quote=count(timing, lambda z: z["old"]),
                 premonth=count(timing, lambda z: z["before_month"]),
                 flags=count(timing, lambda z: bool(z["flags"])),
                 execution_known=count(timing, lambda z: z["report_known"]))
    result = dict(sha256_lf=fingerprints(FILES), design=P, histories=len(points["price"]),
                  route_report_dates=stamps, accounting=clock, checks=error, chain_nodes=size,
                  panels=diagnostics, n=len(table))
    return result, {"slices.csv": table}


def validate(r):
    check_hashes(r, FILES)
    require(r["design"] == P and r["histories"] == 49152 and r["checks"] <= TOL and
            list(r["panels"]) == P["labels"] and r["n"] == len(P["labels"])*N and
            set(r["local_sha256"]) == {"slices.csv"}, "Frozen test and coverage")
    clock = r["accounting"]
    require(clock["n"] == N and clock["known"]+clock["same"] <= N and
            clock["prior_quote"] <= clock["premonth"] <= clock["known"], "Clock coverage")
    for panel in r["panels"].values():
        n, fields = panel["supported"], panel["channels"]
        total = fields["q"]
        m = total["misses"]
        require(list(fields) == Q and n+panel["price_out"] == N and
                m+panel["price_out"] == panel["joint_out"] and
                m == panel["joint_only"]+panel["marginal_q"]-panel["both_marginal_out"] and
                sum(z["missed"] for z in panel["halves"]) == m and
                sum(z["supported"] for z in panel["halves"]) == n, "Projection accounting")
        for z in fields.values():
            require(z["n"] == n and z["same_side"] <= z["on_miss"] <= m and
                    z["robust"] <= z["misses"] == z["above"]+z["below"] == z["on_miss"]+z["on_fit"]
                    and ((z["absolute"] is None) == (z["misses"] < MIN)), "Endpoint counts")
        cal = panel["calendar"]
        require(cal["both_same"] and cal["misses"] == m-cal["removed"]+cal["introduced"],
                "Calendar accounting")
        for label in ("strict", "strict_daily", "unflagged"):
            z = panel[label]
            require(z["n"] <= n and z["misses"] == sum(z["first"].values()) and
                    z["first"]["plan"] == z["same_side_plan"] <= z["at_plan"]["misses"] and
                    z["same_side_total"] <= z["at_report"]["misses"], "Announcement coverage")
        require(panel["strict"]["n"]+panel["unseen"] == n and
                panel["strict"]["misses"] == panel["visible_conditional_misses"] <= m,
                "No contemporaneous disclosure leakage")
        if m >= MIN:
            for k in ["rate", "denom", *COMP]:
                item = panel["parts"][k]
                lo, hi = item["display_outer"]
                require(lo-TOL <= item["aligned"] <= hi+TOL, "Outer rounding bounds")
            for group in (["rate", "denom"], ["sc", "rest"], COMP):
                require(abs(sum(panel["parts"][k]["aligned"] for k in group)-total["absolute"]) < TOL,
                        "One common witness")
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--version", choices=["A", "B"], required=True)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--public", action="store_true")
    args = p.parse_args()
    summary, tables = run(args.study, args.version)
    checked = validate(finish(private_directory(args.dest), summary, tables))
    if args.public:
        write_json(OUT, checked)
    elif OUT.exists():
        require(read(OUT) == checked, "Independent replay discrepancy")
    print(checked["histories"], checked["checks"], checked["local_sha256"])
