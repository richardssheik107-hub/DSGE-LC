"""Do physical quantities constrain the timing of SC-route output independently of quotations?"""

import argparse
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from .emp_ore_data import DESIGN, INPUTS, MONTHS, build
from .record import close, fingerprints, finish, months, private_directory, require

FILES = [Path(__file__), *INPUTS]
LAGS = DESIGN["lags"]
E = DESIGN["envelope"]
RECENT = months(E["start"], E["end"])
LONG = ["base", "before", "first", "trim", "day", "battery", "prior", "concurrent",
        "origin", "invoice", "trim_ends", "matched_route"]


def calendar_shift(m, lag):
    i = MONTHS.index(m) - lag
    require(0 <= i < len(MONTHS), "Calendar boundary")
    return MONTHS[i]


def sample(group, variant):
    if group == "new":
        return RECENT
    seq = (months("2023-04", "2026-06") if group == "route" else months("2021-10", "2025-09"))
    keep = []
    for m in seq:
        dep = {calendar_shift(m, k) for k in range(-1, 4)}
        if min(dep) < "2025-01" <= max(dep):
            continue
        if group == "route" and min(dep) < "2023-10" <= max(dep):
            continue
        if variant == "before" and m >= "2025-01":
            continue
        if variant == "trim" and dep.intersection(months("2023-04", "2023-06")):
            continue
        if (variant == "matched_route" or group == "rate") and m < "2023-02":
            continue
        keep.append(m)
    return keep[1:-1] if variant == "trim_ends" else keep


def growth(d, name, m, daily=False):
    def level(r):
        if name in ("rel", "th_rel"):
            p = name[:-3]
            return float(r[p + "sc"]) / float(r[p + "other"])
        if name in ("sc6", "spot", "usd"):
            scale = float(r["fx"]) if name == "usd" else 1.
            return float(r[name]) * scale / float(r["cpi"])
        return float(r[name]) / (float(r["days"]) if daily and name != "rate" else 1)

    return math.log(level(d[m]) / level(d[calendar_shift(m, 1)]))


def matrix(d, group, variant, ore, y, lag):
    records, touch = [], []
    seq = sample(group, variant)
    for m in seq:
        n = calendar_shift(m, lag)
        source_months = {m, n}
        x = growth(d, ore, n, variant == "day")
        target = growth(d, y, m, variant == "day")
        if group == "new":
            controls = [growth(d, "real10", m), growth(d, "national_plan", m)]
        elif group == "route":
            controls = []
        else:
            t = calendar_shift(m, 0 if variant == "concurrent" else 1)
            a = calendar_shift(m, 1 if variant == "prior" else 0)
            source_months.update((t, a))
            controls = [growth(d, c, t) for c in ("sc6", "spot")]
            controls.append(growth(d, "battery" if variant == "battery" else "lfp", a, variant == "day"))
            if variant == "invoice":
                controls.append(growth(d, "usd", t))
        records.append([target, x, *controls])
        touch.append(source_months.union(calendar_shift(t, 1) for t in source_months))
    return seq, np.array(records), touch


def fit(x, y):
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    require(rank == x.shape[1] and len(y) > rank + 1, "Insufficient variation")
    return beta


def pair(data):
    both = data[:, :2]
    x = np.column_stack([np.ones(len(data)), data[:, 2:]])
    resid = both - x @ fit(x, both)
    norms = np.linalg.norm(resid, axis=0)
    require(min(norms) > 1e-10, "Collinear proxies")
    return float(resid[:, 0] @ resid[:, 1] / np.prod(norms)), float(
        norms[1] ** 2 / np.sum((both[:, 1] - both[:, 1].mean()) ** 2))


def diagnostics(seq, a, touch, key):
    partial, left = pair(a)
    drops = []
    for omit in sorted(set.union(*touch)):
        ix = [i for i, s in enumerate(touch) if omit not in s]
        drops.append(dict(**key, omit=omit, n=len(ix), partial=pair(a[ix])[0]))
    result = dict(**key, n=len(seq), raw=pair(a[:, :2])[0], partial=partial, ore_variance_left=left,
                  omit_min=min(r["partial"] for r in drops), omit_max=max(r["partial"] for r in drops),
                  versus_sc6=None, versus_spot=None, versus_demand=None, sc6_baseline=None,
                  sc6_given_volume=None)
    if key["group"] in ("core", "rate"):
        result.update(versus_sc6=pair(a[:, [1, 2]])[0], versus_spot=pair(a[:, [1, 3]])[0],
                      versus_demand=pair(a[:, [1, 4]])[0],
                      sc6_baseline=pair(a[:, [0, *range(2, a.shape[1])]])[0],
                      sc6_given_volume=pair(a[:, [0, 2, 1, *range(3, a.shape[1])]])[0])
    elif key["group"] == "new":
        result.update(versus_spot=pair(a[:, [1, 2]])[0], versus_demand=pair(a[:, [1, 3]])[0])
    return result, drops


def holdout(seq, a, lag):
    """Use observed controls for conditional reconstruction only. No fitted data from future rows."""
    data = np.column_stack([np.ones(len(a)), a[:, 2:], a[:, 1]])
    errors = []
    for j, m in enumerate(seq):
        if m < "2024-05":
            continue
        ix = [i for i, t in enumerate(seq) if t <= calendar_shift(m, 3)]
        obs = a[j, 0]
        no = data[j, :-1] @ fit(data[ix, :-1], a[ix, 0])
        with_q = data[j, :] @ fit(data[ix], a[ix, 0])
        errors.append(dict(month=m, lag=lag, train_last=seq[ix[-1]], n=len(ix), zero=obs,
                           controls=obs - no, extended=obs - with_q))
    return errors, dict(lag=lag, n=len(errors), **{k: math.sqrt(np.mean([r[k] ** 2 for r in errors]))
                                                 for k in ("zero", "controls", "extended")})


def cases():
    for v in LONG:
        x = {"first": "early", "origin": "au"}.get(v, "conc")
        for y in (["rel", "sc"] if v == "base" else ["rel"]):
            yield "core", v, x, y
    yield "rate", "base", "conc", "rate"
    for g in ["route", "new"]:
        for x in (["conc", "au", "mine"] if g == "route"
                  else ["conc", "smm_physical_t", "smm_lce_t", "mine"]):
            for y in ("th_rel", "th_sc", "rate"):
                yield g, "base", x, y


def links(d):
    scores, omissions, errors, checks = [], [], [], []
    for g, v, x, y in cases():
        for lag in LAGS:
            seq, a, footprint = matrix(d, g, v, x, y, lag)
            key = dict(group=g, variant=v, source=x, target=y, lag=lag)
            score, drops = diagnostics(seq, a, footprint, key)
            scores.append(score)
            omissions.extend(drops)
            if (g, v, y) == ("core", "base", "rel") and lag >= 0:
                err, summary = holdout(seq, a, lag)
                errors.extend(err)
                checks.append(summary)
    return scores, omissions, errors, checks


def predictors(d, sample, lagmax, constant=False, draw=False):
    """Bounds in printed units. Allow every use of an uncertain observation its own favorable value."""
    lo, hi, quantities = [], [], []
    for m in sample:
        lows, highs = [], []
        for field, half in (("smm_lce_t", "smm_lce_half_t"), ("mine", None)):
            for j in range(lagmax + 1):
                r = d[calendar_shift(m, j)]
                mu = float(r[field])
                gap = E["mine_half"] if half is None else float(r[half])
                require(mu > gap >= 0., "Positive batch")
                lows.append(mu - gap)
                highs.append(mu + gap)
        if constant:
            lows.append(1.)
            highs.append(1.)
        if draw:
            lows.append(-float(d[m]["stock_hi"]))
            highs.append(-float(d[m]["stock_lo"]))
        lo.append(lows)
        hi.append(highs)
        quantities.append(float(d[m]["th_sc"]))
    return np.array(lo), np.array(hi), np.array(quantities)


def bound(lo, hi, q, qhalf):
    """Lower bound for max absolute error / displayed output. Also check a dual certificate."""
    require((lo <= hi).all() and np.min(q) > qhalf >= 0., "Envelope ordering")
    b = np.r_[q + qhalf, -q + qhalf]
    div = np.r_[q, q]
    x = np.vstack([lo, -hi]) / div[:, None]
    scale = np.max(np.abs(x), axis=0)
    scale[scale == 0.] = 1.
    a = np.column_stack([x / scale, -np.ones(len(b))])
    cost = np.r_[np.zeros(len(scale)), 1.]
    res = linprog(cost, A_ub=a, b_ub=b/div, bounds=(0., None), method="highs")
    require(res.success, "Envelope optimizer failure")
    dual = res.ineqlin.marginals
    require(np.max(a @ res.x - b/div) < 1e-7 and np.max(dual) <= 1e-8 and
            np.max(a.T @ dual - cost) < 1e-7, "Certificate feasibility")
    close(float(res.fun), float(dual @ (b / div)), 1e-7)
    beta = res.x[:-1] / scale
    return float(res.fun), beta, dual


def envelopes(d):
    summary, evidence, omissions = [], [], []
    for name, lag, constant, draw in (("base", 2, False, False), ("delay3", 3, False, False),
                                       ("constant", 2, True, False), ("stock", 2, False, True),
                                       ("july", 2, False, False)):
        seq = RECENT + (["2026-07"] if name == "july" else [])
        lo, hi, q = predictors(d, seq, lag, constant, draw)
        error, beta, dual = bound(lo, hi, q, E["q_half"])
        for i, m in enumerate(seq):
            lower, upper = lo[i] @ beta, hi[i] @ beta
            e = max(lower - q[i] - E["q_half"], q[i] - E["q_half"] - upper, 0.) / q[i]
            require(e < error + 1e-7, "Envelope path")
            evidence.append(dict(case=name, month=m, output=q[i], lower=lower, upper=upper,
                                 loadings="|".join(map(str, beta)),
                                 min_gap=e, dual_high=dual[i], dual_low=dual[i + len(seq)]))
        touch = [{calendar_shift(m, j) for j in range(lag + 1)} for m in seq]
        drops = []
        for raw in sorted(set.union(*touch)):
            idx = [j for j, used in enumerate(touch) if raw not in used]
            gap = bound(lo[idx], hi[idx], q[idx], E["q_half"])[0]
            drops.append(dict(case=name, omit=raw, n=len(idx), gap=gap))
        omissions.extend(drops)
        summary.append(dict(case=name, n=len(seq), error=error, min_omit=min(r["gap"] for r in drops),
                            max_omit=max(r["gap"] for r in drops)))
    return summary, evidence, omissions


def timing(d):
    times = []
    for m in months("2024-07", "2026-06"):
        for lag in (0, 1, 2):
            u = calendar_shift(m, lag)
            if not d[u]["smm_issued"]:
                continue
            days = [d[u]["smm_issued"], d[calendar_shift(u, 1)]["smm_issued"]]
            when = max(days)
            times.append(dict(month=m, lag=lag, physical_month=u, issued=when,
                              before_plan=int(when < d[m]["plan_date"][:10]),
                              before_day=int(when < d[m]["day10"]),
                              same_scope=int(d[u]["tax"] == d[calendar_shift(u, 1)]["tax"])))
    result = []
    for lag in (0, 1, 2):
        x = [r for r in times if r["lag"] == lag and r["same_scope"]]
        result.append(dict(lag=lag, n=len(x), before_plan=sum(a["before_plan"] for a in x),
                           before_day=sum(a["before_day"] for a in x)))
    return times, result


def lead_checks(d):
    links = []
    for m in months("2025-04", "2026-11"):
        x, y = d[m], d[calendar_shift(m, 1)]

        def sign(key):
            diff = float(x[key]) - float(y[key])
            gap = float(x[key[:-1] + "half_t"]) + float(y[key[:-1] + "half_t"])
            return "up" if diff > gap else "down" if diff < -gap else "unclear"

        links.append(dict(month=m, lce=sign("smm_lce_t"), physical=sign("smm_physical_t"),
                          stock=x["stock_sign"], stock_print=x["stock_sign_print"],
                          th_output=(int(float(x["th_sc"]) > float(y["th_sc"])) if x["th_sc"] else None),
                          hc_output=(int(float(x["hc_sc"]) > float(y["hc_sc"])) if
                                     m >= "2026-08" and x["hc_sc"] and y["hc_sc"] else None)))
    records = []
    for a, b in (("lce", "physical"), ("lce", "stock"), ("lce", "stock_print")):
        rows = [z for z in links if b == "physical" or z["month"] in RECENT]
        valid = [z for z in rows if z[a] in ("up", "down") and z[b] in ("up", "down")]
        records.append(dict(pair=b, n=len(rows), clear=len(valid), agree=sum(z[a] == z[b] for z in valid)))
    return links, records


def run(base, out):
    out = private_directory(out)
    data, versions = build(base)
    scores, drops, errors, checks = links(data)
    bounds, paths, leave = envelopes(data)
    dates, clocks = timing(data)
    direction, signs = lead_checks(data)
    counts = {k: sum(r[k] not in (None, "") for r in data.values())
              for k in ("conc", "au", "mine", "smm_physical_t", "smm_lce_t", "th_sc", "national_plan")}
    headline = []
    for s in scores:
        if s["variant"] == "base":
            headline.append({k: round(v, 7) if isinstance(v, float) else v for k, v in s.items()
                             if v is not None})
    summary = dict(sha256_lf=fingerprints(FILES), registered=DESIGN["registered_local"], coverage=counts,
                   issues=len(versions), checks=checks, bounds=bounds, clocks=clocks, signs=signs,
                   sensitivity_lag1=[dict(case=s["variant"], n=s["n"], partial=round(s["partial"], 7))
                                     for s in scores if s["group"] == "core" and s["target"] == "rel"
                                     and s["lag"] == 1],
                   headline=headline)
    return finish(out, summary, {"aligned.csv": data.values(), "mines.csv": versions, "scores.csv": scores,
                                  "sensitivity.csv": drops, "history.csv": errors, "fits.csv": paths,
                                  "bounds.csv": leave, "timing.csv": dates, "signs.csv": direction})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result = run(args.base, args.out)
    print(result["coverage"], result["bounds"])
