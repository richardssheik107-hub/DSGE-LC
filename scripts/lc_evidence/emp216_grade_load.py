"""Capacity and rate diagnostics for the selected product pair. Keep incompatible observations.

2026-12-25 15:56 +08, before computing fits: check each of EA and TH printed rates against
both smelting and total output divided by the same EA capacity band. Compare 2024 and 2025+
separately, retaining each mismatch. This is a scope check, never a replacement policy.
"""

import math
from pathlib import Path

import numpy as np

from . import emp216_grade_panel as panel
from .emp216_grade_analysis import projection
from .emp216_grade_switch import cubic, percentile_prices, quotes
from .record import ROOT, VERIFY, close, mapped, months, read, require, rows

DESIGN = ROOT / "references/lc_evidence_emp216_grade_load_20261225.json"
DENOMINATOR = VERIFY / "lc_evidence_sc_denominator_20261225.json"
PRINTED = VERIFY / "lc_evidence_production_followup_20261225.json"
FILES = [DESIGN, DENOMINATOR, PRINTED, Path(__file__)]
PERIODS = read(DESIGN)["periods"]


def sub(a, b):
    return a[0]-b[1], a[1]-b[0]


def identity(q, k, u):
    """Project the log strip q=k+u on the axes and u-k. Opposite extrema coexist."""
    left, right = max(q[0], k[0]+u[0]), min(q[1], k[1]+u[1])
    if left > right:
        return {}
    cap = max(k[0], left-u[1]), min(k[1], right-u[0])
    rate = max(u[0], left-k[1]), min(u[1], right-k[0])
    return dict(q=(left, right), k=cap, u=rate, difference=sub(rate, cap))


def band(a, b):
    require(0 < a <= b, "Positive levels")
    return math.log(a), math.log(b)


def rate(x):
    return band((x-.5)/100, (x+.5)/100)


def panel_inputs(root, output):
    data = root.parent / "供给扩张_20261225"
    cap = data / "同源口径A/核验"
    prior = read(DENOMINATOR)["local_sha256"]
    chart = rows(cap / "charts.csv", prior["charts.csv"])
    by_date = {(r["issue"], r["month"]): r for r in chart}
    m = mapped(rows(cap / "monthly.csv", prior["monthly.csv"]), "month")
    archive = root.parent / "改期与市场_20261225/产量延续A/核验/vintages.csv"
    report = mapped([r for r in rows(archive, read(PRINTED)["local_sha256"]["vintages.csv"])
                     if r["source"] == "th0723"], "month")
    require(sorted(m) == sorted(report) == months("2024-02", "2026-06"), "TH calendar")
    for t, obs in m.items():
        for route in ("sc", "mica", "salt"):
            close(float(report[t][route]), float(output[t][route]))
            close(float(report[t][route+"_rate"]), float(output[t]["u_"+route]))
        require(obs["primary_issue"] == "2026-11-27", "EA vintage")
        for date in ("2026-11-27", "2026-12-18"):
            r = by_date[date, t]
            for k in ("primary", "hydroxide"):
                close(float(obs[k]), float(r[k]))
                require(round(float(r[k+"_rate"])) == int(obs[k+"_rate"]), "EA rounded rate")
    h = data / "转产A/核验"
    checks = {(r["month"], r["pt"]): r for r in panel.source(h, "sc_switch", "checks.csv")}
    bars = mapped([r for r in panel.source(h, "sc_switch", "bars.csv") if r["issue"] == "EA20261221"], "month")
    return m, checks, bars


def physical(q, cap, x, bar, point, direct):
    def v(k):
        return float(cap[k])
    suffix = "_wide" if point == "0.5" else ""
    sch = "sc_direct" if direct else "sc"
    ks = band(v(sch+"_low"+("" if direct else suffix)), v(sch+"_high"+("" if direct else suffix)))
    kh = band(v("hydroxide_low"+suffix), v("hydroxide_high"+suffix))
    for a, b in zip(kh, ("h0", "h1"), strict=True):
        close(a, math.log(float(x[b])))
    if not direct:
        # Recompute the residual interval without using SC output or its rate.
        for endpoint, sign in zip(ks, (-1, 1), strict=True):
            total = v("primary_"+("low" if sign < 0 else "high")+suffix)
            other = sum((float(q[k])-sign*.5)*100/(float(q["u_"+k])+sign*.5) for k in ("mica", "salt"))
            close(endpoint, math.log(total-other))
    prefix = "joint" if x["balance"] else "smelt"
    qh = band(float(x[prefix+"_low"]), float(x[prefix+"_high"]))
    qs = band(float(q["sc"])-.5, float(q["sc"])+.5)
    uh, ut, us = rate(v("hydroxide_rate")), rate(v("hydroxide_rate_th")), rate(float(q["u_sc"]))
    total, half = float(bar["total"]), 2*float(point)*float(bar["total_scale"])
    lo, hi = total-half, total+half
    if x["balance"]:
        t = float(x["balance"])
        lo, hi = max(lo, t-.5), min(hi, t+.5)
    all_h = band(lo, hi)
    h, s = identity(qh, kh, uh), identity(qs, ks, us)
    require(int(bool(h)) == int(x["joint_ok" if x["balance"] else "direct_ok"]), "Hydroxide conflict status")
    flags = dict(ea_smelt=bool(h), ea_all=bool(identity(all_h, kh, uh)),
                 th_smelt=bool(identity(qh, kh, ut)), th_all=bool(identity(all_h, kh, ut)), sc=bool(s))
    intervals = dict(output=sub(qh, qs), rate=sub(uh, us), capacity=sub(kh, ks))
    intervals["gap"] = sub(sub(intervals["output"], intervals["rate"]), intervals["capacity"])
    if h and s:
        for k in h:
            intervals["joint_"+k] = sub(h[k], s[k])
    centers = dict(reported=math.log(v("hydroxide_rate")/float(q["u_sc"])),
                   alternative=math.log(v("hydroxide_rate_th")/float(q["u_sc"])))
    return flags, intervals, centers


def score(table, layers, use_total):
    a = np.array([[r[k] for k in ("target", "spread", "common", "days", "primary")] for r in table])
    if not use_total:
        a = a[:, :-1]
    rho, e, norms = projection(a)
    # w on levels, not on changes. Shared monthly readings cannot be chosen twice.
    w = -np.diff(np.r_[0., e[:, 1]/np.prod(norms), 0.])
    result = dict(n=len(a), partial=rho)
    for name in ("reported", "alternative"):
        rate_series = np.array([z[2][name] for z in layers])
        result[name] = projection(np.column_stack((np.diff(rate_series), a[:, 1:])))[0]
        result[name+"_score"] = float(w @ rate_series)
    for k in sorted(set.intersection(*(set(z[1]) for z in layers))):
        endpoints = w[:, None]*np.array([z[1][k] for z in layers])
        result[k] = [float(f(endpoints, axis=1).sum()) for f in (np.min, np.max)]
    require(result["output"][0] <= rho <= result["output"][1], "Center falls outside output bands")
    return result


def order_checks(table, layers, daily, use_total):
    """After seeing the mean result, ask if a single fixed quantile could overturn it."""
    quotes0 = [table[0]["base"], *[r["prior"] for r in table]]
    weights, changes = percentile_prices(daily, quotes0)
    outputs = []
    for i in range(len(weights)):
        subset = [dict(r, spread=s, common=c) for r, (s, c) in zip(table, changes[:, i, :], strict=True)]
        outputs.append(score(subset, layers, use_total))
    result = dict(percentiles=len(weights))
    for k in ("joint_q", "joint_u", "joint_difference"):
        result[k] = dict(min_low=min(x[k][0] for x in outputs), max_high=max(x[k][1] for x in outputs),
                         low_positive=sum(x[k][0] > 0 for x in outputs))
    # For quantities alone, check all fixed mixtures of percentiles AND the reading bands.
    # The perturbation of the first difference has norm at most ||r[:-1]+r[1:]||.
    # Projecting off fixed controls and the varying common price cannot increase that norm.
    levels = np.asarray([row[1]["joint_q"] for row in layers])
    radius = (levels[:, 1]-levels[:, 0])/2
    base = np.asarray([[r[k] for k in ("target", "spread", "common", "days", "primary")]
                       for r in table])[:, :(5 if use_total else 4)]
    _, _, norms = projection(base)
    z = np.column_stack((np.ones(len(table)), base[:, 3:]))
    ortho, _ = np.linalg.qr(z)
    def remove(a):
        return a - ortho @ (ortho.T @ a)
    y = remove(np.diff(levels.mean(axis=1)))
    x, c = remove(changes[:, :, 0]), remove(changes[:, :, 1])
    denom = np.prod(norms)*np.linalg.norm(c @ weights)**2
    middle = float(cubic(y, x, c).min()/denom)
    penalty = float(np.linalg.norm(radius[:-1]+radius[1:])*np.linalg.norm(x, axis=0).max()
                    * np.linalg.norm(c, axis=0).max()**2/denom)
    result["quantity_all_weights"] = dict(min_mid=middle, reading_allowance=penalty, lower=middle-penalty)
    return result


def allocation(root, output, trace):
    cap, x, bars = panel_inputs(root, output)
    daily = quotes(root, output)
    one = mapped(trace, "month")
    frames, checks, scopes = [], {}, {}
    for point in ("0.12", "0.5"):
        observed = {t: physical(output[t], m, x[t, point], bars[t], point, False) for t, m in cap.items()}
        for t, (flags, intervals, centers) in observed.items():
            frames.append(dict(month=t, point=point, **flags, **centers,
                               **{k+"_"+b: intervals[k][i] for k in ("output", "rate", "capacity", "gap")
                                  for i, b in enumerate(("lo", "hi"))}))
        scopes[point] = {}
        for segment in ("2024", "2025_on"):
            rr = [obs[0] for t, obs in observed.items() if (t[:4] == "2024") == (segment == "2024")]
            scopes[point][segment] = dict(n=len(rr), **{k: sum(r[k] for r in rr) for k in rr[0]})
        checks[point] = {}
        for key, (a, b) in PERIODS.items():
            table = [one[t] for t in months(a, b)]
            dates = [table[0]["prior"], *[r["month"] for r in table]]
            data = [physical(output[t], cap[t], x[t, point], bars[t], point, True) if key == "early_direct"
                    else observed[t] for t in dates]
            checks[point][key] = dict(missing_identity=sum(not ("joint_q" in u[1]) for u in data),
                                      primary=score(table, data, True), no_total=score(table, data, False))
            if point == "0.5" and key.startswith("compatible"):
                for field, use in (("primary", True), ("no_total", False)):
                    checks[point][key][field]["by_day"] = order_checks(table, data, daily, use)
    return dict(load_checks=checks, load_scopes=scopes), frames
