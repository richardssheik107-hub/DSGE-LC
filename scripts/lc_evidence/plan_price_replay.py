"""Dated errors of LC production outlooks versus nominal spot changes known at publication."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import forward_orders as fo
from .record import (VERIFY, check_hashes, close, doc, finish, fingerprints, mapped,
                     measurement, months, private_directory, read, require, rows, write_json)

sc = fo.sc
OUT = VERIFY / "lc_evidence_plan_price_replay_20261220.json"
FILES = [Path(__file__).resolve(), Path(fo.__file__), fo.SPEC, fo.OUT, Path(sc.__file__),
         sc.SPEC, sc.OUT, Path(sc.smm.__file__), sc.smm.SPEC, sc.smm.OUT, sc.smm.PHASE1,
         doc("measurement")]
CAL = [*sc.PLAN["features"], "lc_plan"]
SHORT = ["spot", "ore"]
MODELS = {"zero": [], "mean": [], "calendar": CAL, "quotes": SHORT, "full": CAL + SHORT}
LAGGED = {"last": [], "repeat": ["prior_error"], "augmented": [*CAL, *SHORT, "prior_error"]}
RULE = dict(
    window=["2022-11", "2025-03"], early={"2025-01": "2024-11", "2025-02": "2024-12"},
    outcome="first ordinary monthly growth minus plan, percentage points",
    monthly="100 log change of arithmetic mean nominal spot over the last two closed months",
    training="strictly before publication day, contemporaneous prior observation only as input",
    modes=["expanding", "rolling", "locked", "delayed", "older", "regular", "completed"],
    minimum=8, tail=6, penalty=1., delay=5, cases=MODELS, lagged=LAGGED,
    primary="mean and full: paired MAE reduction, also compare directly with zero correction",
    anchored="zero correction plus one slope through the origin, unit penalty after RMS scaling",
    endpoints="all 16 interval endpoint assignments, update both training and scoring",
    subsets=["no_early", "complete_label", "split", "no_q1", "points", "first_half", "last_half"],
    status="historical replay after inspecting aggregate sample, no prospective validation",
)


def nominal(spot, issue, delay=0, older=False):
    """The month containing the first excluded day never counts as a completed month."""
    visible = [(d, p) for d, p in spot if d < issue[:10]]
    require(0 <= delay < len(visible) and [d for d, _ in visible] == sorted({d for d, _ in visible}),
            "Quote date order")
    cutoff = visible[-delay][0] if delay else issue[:10]
    end = sc.lag_month(cutoff[:7])
    if older:
        end = sc.lag_month(end)
    start = sc.lag_month(end)
    require(sc.stamp(end) < cutoff <= issue[:10], "Open calendar month")
    means, log = [], {}
    for term, m in (("old", start), ("new", end)):
        quotes = [(d, p) for d, p in visible if d[:7] == m]
        require(quotes and all(np.isfinite(p) and p > 0 for d, p in quotes), "No usable month")
        means.append(float(np.mean([p for d, p in quotes])))
        log.update({term+"_month": m, term+"_n": len(quotes), term+"_first": quotes[0][0],
                    term+"_last": quotes[-1][0], term+"_average": means[-1]})
    return dict(monthly=100*np.log(means[-1]/means[0]), quote_cutoff=cutoff, **log)


def inputs(base):
    home = base/"第一阶段_产业依据与方程检验/研究复核"
    folder = base/"合同与生产_20261220/前瞻对照/正式核验"
    earlier = rows(folder/"inputs.csv", read(fo.OUT)["local_sha256"]["inputs.csv"])
    control = mapped([r for r in earlier if r["target"] == "now"], "month")
    archive = sc.smm.archive(base, base/"生产决策_20261220/产量预期/原件")
    raw = [r for r in archive if r["low"] is not None]
    daily = measurement(home, "daily_local.csv", "计算结果")
    spot = [(r["date"], float(r["P"])) for r in daily if r["P"]]
    common = [(r["date"], float(r["P"]), float(r["sc6_usd"])) for r in daily if r["P"] and r["sc6_usd"]]
    clock = rows(base/"生产决策_20261220/产量预期/核算/clock.csv",
                 read(sc.smm.OUT)["local_sha256"]["clock.csv"])
    require([r["month"] for r in raw] == list(control) == months(*RULE["window"]), "Support")
    for i, r in enumerate(raw):
        m, issue = r["month"], r["reported"]
        ref = control[m]
        require(ref["issue"] == issue and ref["sha"] == r["sha256"] and
                issue[:10] < r["release"][:10] and r["release"] == ref["release"], "Dated plan")
        close(r["actual_pct"], float(ref["y"]))
        close((r["low"] + r["high"])/2, float(ref["lc_plan"]))
        for delay, key in [(0, "spot"), (5, "spot_old")]:
            z = sc.quote_features(common, issue, delay)
            close(z["spot"], float(ref[key]))
            close(z["ore"], float(ref[key.replace("spot", "ore")]))
        if i:
            prior = raw[i-1]
            require(prior["release"] == issue and prior["actual_sha256"] == r["sha256"],
                    "Previous outcome in same report")
            close(prior["actual_pct"], float(ref["previous"]))
        r["previous"] = float(ref["previous"])
        r["split"] = clock[i]["split"] == "True"
        require(clock[i]["month"] == m, "Clock month")
    return raw, spot, common


def panel(raw, spot, common, mode="expanding"):
    delay = RULE["delay"] if mode == "delayed" else 0
    data = []
    for r in raw:
        m, issue = r["month"], r["reported"]
        previous = sc.lag_month(m)
        require(issue[:7] in (m, previous) and issue[:10] < r["release"][:10], "Origin")
        x = nominal(spot, issue, delay, mode == "older")
        prices = sc.quote_features(common, issue, delay)
        early = issue[:7] < m
        if mode not in ("delayed", "older"):
            require(x["new_month"] == (sc.lag_month(previous) if early else previous), "Lag")
        if data:
            require(data[-1]["month"] == previous and data[-1]["release"] == issue, "Prior release")
        data.append(dict(month=m, issue=issue, release=r["release"], target="error",
                         actual=r["actual_pct"], low=r["low"], high=r["high"], previous=r["previous"],
                         early=early, split=r["split"], complete=r["release"][:10] > sc.stamp(m),
                         point=r["low"] == r["high"], **x, **prices, **sc.calendar_features(m)))
    return assign(data)


def assign(data, endpoints=None):
    result = []
    for r in data:
        p = r[endpoints[r["month"]]] if endpoints and not r["point"] else (r["low"] + r["high"])/2
        result.append(dict(r, lc_plan=p, y=r["actual"]-p, prior_error=result[-1]["y"] if result else None))
    return result


def history(data, cutoff, mode):
    sample = [r for r in data if r["release"][:10] < cutoff[:10]]
    require(all(r["issue"][:10] < r["release"][:10] for r in sample), "Outcome date")
    return sample[-RULE["minimum"]:] if mode == "rolling" else sample


def anchored(train, test):
    x, y = [np.asarray([r[k] for r in train]) for k in ("monthly", "y")]
    scale = np.linalg.norm(x)
    require(scale > 0, "Zero monthly variation")
    val = test["monthly"] * (x@y) / ((1+RULE["penalty"])*(x@x))
    alt = np.linalg.lstsq(np.r_[x, scale*RULE["penalty"]**.5][:, None], np.r_[y, 0], rcond=None)[0][0]
    return float(val), abs(float(val-test["monthly"]*alt))


def predict(train, r, name, cols):
    if name == "zero":
        baseline, a = 0., 0.
        expanded, b = anchored(train, r)
    elif name == "last":
        baseline, a = r["prior_error"], 0.
        expanded, b = anchored([dict(t, y=t["y"]-t["prior_error"]) for t in train], r)
        expanded += baseline
    else:
        baseline, a = fo.fit(train, r, cols, RULE["penalty"])
        expanded, b = fo.fit(train, r, cols + ["monthly"], RULE["penalty"])
    require(max(a, b) < 1e-9, "Independent least squares")
    return baseline, expanded, max(a, b)


def replay(data, mode="expanding", lagged=False, scenario="mid"):
    sample = [r for r in data if (not lagged or r["prior_error"] is not None) and
              (mode != "regular" or not r["early"]) and (mode != "completed" or r["complete"])]
    tests = [r for r in sample if len(history(sample, r["issue"], mode)) >= RULE["minimum"]]
    if mode == "locked":
        tests = tests[-RULE["tail"]:]
    result = []
    for r in tests:
        freeze = tests[0]["issue"] if mode == "locked" else r["issue"]
        train = history(sample, freeze, mode)
        require(max(t["release"][:10] for t in train) < freeze[:10] <= r["issue"][:10] and
                max(t["month"] for t in train) < r["month"], "Historical training only")
        for name, cols in (LAGGED if lagged else MODELS).items():
            baseline, aug, dt = predict(train, r, name, cols)
            _, moved, dm = predict(train, dict(r, monthly=r["monthly"]+1.), name, cols)
            result.append(dict(mode=mode, scenario=scenario, model=name, month=r["month"],
                               issue=r["issue"], cutoff=freeze, last=train[-1]["release"],
                               training="|".join(t["month"] for t in train), trained=len(train),
                               release=r["release"], closed_month=r["new_month"],
                               y=r["y"], baseline=baseline, augmented=aug, delta=max(dt, dm), slope=moved-aug))
    return result


def score(items, sensitivity=False):
    n = len(items)
    if n < 4:
        return {"n": n}
    y, a, b, slopes = [np.array([r[k] for r in items]) for k in ("y", "baseline", "augmented", "slope")]
    x, z, c = np.abs(y-a), np.abs(y-b), np.abs(y)
    def rmse(v):
        return float(np.sqrt(np.mean(v*v)))
    rec = dict(n=n, mae=float(x.mean()), augmented=float(z.mean()), zero=float(c.mean()),
               rmse=rmse(x), augmented_rmse=rmse(z), zero_rmse=rmse(c),
               gain=float(np.mean(x-z)), against_zero=float(np.mean(c-z)),
               wins=int((x-z > 1e-10).sum()), beat_zero=int((c-z > 1e-10).sum()),
               positive_slope=int((slopes > 1e-10).sum()), median_gain=float(np.median(x-z)))
    if sensitivity:
        for start, tag in ((x, "base"), (c, "zero")):
            diff = start-z
            for width in (1, 2):
                changes = [float((diff.sum()-diff[i:i+width].sum())/(n-width)) for i in range(n-width+1)]
                rec[f"leave_{tag}_{width}"] = [min(changes), max(changes)]
    return rec


def overview(items, names):
    return {k: score([r for r in items if r["model"] == k], True) for k in names}


def subgroups(items, data):
    by_month = mapped(data, "month")
    result = {}
    for name in MODELS:
        main = [r for r in items if r["model"] == name]
        selects = dict(no_early=lambda r: not r["early"], complete_label=lambda r: r["complete"],
                       split=lambda r: r["split"], no_q1=lambda r: int(r["month"][5:]) > 3,
                       points=lambda r: r["point"])
        values = {k: score([r for r in main if fn(by_month[r["month"]])]) for k, fn in selects.items()}
        result[name] = dict(**values, first_half=score(main[:10]), last_half=score(main[10:]))
    return result


def endpoints(data, predictions):
    intervals = [r["month"] for r in data if not r["point"]]
    require(len(intervals) == 4, "Four intervals")
    totals = []
    for choices in product(("low", "high"), repeat=len(intervals)):
        scenario = "".join(s[0] for s in choices)
        data_variant = assign(data, dict(zip(intervals, choices, strict=True)))
        run = replay(data_variant, scenario=scenario)
        predictions.extend(run)
        totals.append(overview(run, MODELS))
    def span(name, k):
        a = [r[name][k] for r in totals]
        return [min(a), max(a)]
    return {name: {k: span(name, k) for k in ("gain", "against_zero", "augmented")} for name in MODELS}


def ceiling(x, y):
    """Retrospective affine lower loss bounds, never used as forecasts."""
    from scipy.optimize import linprog

    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(y)
    require(len(x) == n and n >= 4 and np.std(x) > 1e-12 and np.std(y) > 1e-12, "Affine domain")
    # At fixed slope the optimum intercept is a median. The ordering of the residuals
    # changes only when two lines meet. Test every slope at which such a change occurs.
    dx = x[:, None]-x[None, :]
    dy = y[:, None]-y[None, :]
    slope = np.r_[0., dy[dx != 0]/dx[dx != 0]]
    resid = y[:, None]-x[:, None]*slope
    best = float(np.min(np.mean(abs(resid-np.median(resid, axis=0)), axis=0)))
    a = np.column_stack([np.ones(n), x])
    block = np.vstack([a, -a])
    constraints = np.column_stack([block, -np.vstack([np.eye(n), np.eye(n)])])
    result = linprog(np.r_[0., 0., np.ones(n)], A_ub=constraints, b_ub=np.r_[y, -y],
                     bounds=[(None, None)]*2+[(0, None)]*n, method="highs")
    require(result.success, "Absolute loss optimum")
    close(best, result.fun/n, 1e-8)
    corr = float(np.corrcoef(x, y)[0, 1])
    raw_rmse = float(np.sqrt(np.mean(y*y)))
    beta = np.linalg.lstsq(a, y, rcond=None)[0]
    rmse_floor = float(np.linalg.norm(y-a@beta)/np.sqrt(n))
    close(rmse_floor**2, float(np.var(y)*max(0., 1-corr*corr)), 1e-9)
    raw = float(np.mean(abs(y)))
    return dict(n=n, corr=corr, zero_mae=raw, zero_rmse=raw_rmse, mae_floor=best, rmse_floor=rmse_floor,
                mae_room=raw-best, rmse_room=raw_rmse-rmse_floor, lp_gap=abs(float(result.fun/n-best)))


def diagnostic(data, tests):
    """Post-replay date attribution, not used to select controls or windows."""
    x, y = [np.array([r[k] for r in data]) for k in ("monthly", "y")]
    scored = np.array([r["month"] in tests for r in data])
    ordinary = np.array([not r["early"] for r in data])
    require(scored.sum() == 20 and not scored[:9].any(), "Scoring split")

    def attribution(start):
        a, b, mask = x[start:], y[start:], scored[start:]
        parts = {}
        for name, use in (("initial", ~mask), ("scored", mask)):
            u, v = a[use], b[use]
            parts[name] = dict(n=len(u), corr=float(np.corrcoef(u, v)[0, 1]),
                               within=float((u-u.mean()) @ (v-v.mean()) / (len(a)-1)))
        between = sum((a[use].mean()-a.mean())*(b[use].mean()-b.mean())*use.sum()
                      for use in (~mask, mask)) / (len(a)-1)
        cov = float(np.cov(a, b)[0, 1])
        close(cov, parts["initial"]["within"]+parts["scored"]["within"]+between)
        return dict(n=len(a), corr=float(np.corrcoef(a, b)[0, 1]), cov=cov,
                    between=float(between), **parts)
    variants = {}
    for tag, use in (("all", scored), ("regular", scored & ordinary)):
        variants[tag] = ceiling(x[use], y[use])
    price, miss = x[scored], y[scored]
    left = [float(np.corrcoef(np.delete(price, i), np.delete(miss, i))[0, 1]) for i in range(len(price))]
    ranges = []
    months_ = [r["month"] for r in data if not r["point"]]
    for z in product(("low", "high"), repeat=len(months_)):
        alt = assign(data, dict(zip(months_, z, strict=True)))
        ranges.append(ceiling(price, np.asarray([r["y"] for r in alt])[scored]))
    spans = {k: [min(r[k] for r in ranges), max(r[k] for r in ranges)] for k in ("corr", "mae_room", "rmse_room")}
    return dict(all=attribution(0), same_28=attribution(1), affine=variants,
                leave_corr=[min(left), max(left)], alternative_endpoints=spans)


def run(base, out):
    source = inputs(base)
    data = panel(*source)
    clock = [{k: r[k] for k in ("month", "issue", "release", "old_month", "new_month",
                                "new_last", "quote_end", "early", "complete", "point", "split")}
             for r in data]
    forecasts, summary, logs, schedule = [], {}, [], {}
    for mode in RULE["modes"]:
        sample = panel(*source, mode=mode) if mode in ("delayed", "older") else data
        if mode in ("expanding", "delayed", "older"):
            logs.extend(dict(mode=mode, **r) for r in sample)
        if mode == "delayed":
            moved = sum(a["new_month"] != b["new_month"] for a, b in zip(data, sample, strict=True))
        records = replay(sample, mode)
        summary[mode] = overview(records, MODELS)
        schedule[mode] = [{k: r[k] for k in ("month", "cutoff", "trained", "last", "closed_month")}
                          for r in records if r["model"] == "mean"]
        forecasts.extend(records)
        if mode == "expanding":
            groups = subgroups(records, data)
    lagged = replay(data, lagged=True)
    forecasts.extend(lagged)
    ranges = endpoints(data, forecasts)
    post = diagnostic(data, {r["month"] for r in schedule["expanding"]})
    report = validate(dict(post_replay=post, sha256_lf=fingerprints(FILES), rule=RULE, clock=clock, schedule=schedule,
                           summary=summary, subgroups=groups, lagged=overview(lagged, LAGGED),
                           endpoints=ranges, moved=moved, predictions=len(forecasts),
                           max_fit_difference=max(r["delta"] for r in forecasts)))
    return finish(private_directory(out), report, {"information.csv": logs, "replay.csv": forecasts})


def check_score(r, n):
    require(r["n"] == n, "Forecast count")
    if n < 4:
        return
    close(r["gain"], r["mae"]-r["augmented"])
    close(r["against_zero"], r["zero"]-r["augmented"])
    require(0 <= r["wins"] <= n and 0 <= r["positive_slope"] <= n and 0 <= r["beat_zero"] <= n,
            "Win counts")
    for mae, rmse in (("mae", "rmse"), ("augmented", "augmented_rmse"), ("zero", "zero_rmse")):
        require(0 <= r[mae] <= r[rmse]+1e-10, "RMSE and MAE")


def validate(v):
    check_hashes(v, FILES)
    require(v["rule"] == RULE and v["max_fit_difference"] < 1e-9, "Rule")
    raw = v["clock"]
    require([r["month"] for r in raw] == months(*RULE["window"]) and
            {r["month"]: r["new_month"] for r in raw if r["early"]} == RULE["early"], "Early plans")
    require([r["issue"] for r in raw[1:]] == [r["release"] for r in raw[:-1]], "Consecutive reports")
    by_month = mapped(raw, "month")
    for row in raw:
        require(row["early"] == (row["issue"][:7] < row["month"]) and
                row["complete"] == (row["release"][:10] > sc.stamp(row["month"])), "Vintage flags")
        require(row["old_month"] == sc.lag_month(row["new_month"]) and
                row["new_month"] == sc.lag_month(row["issue"][:7]) and
                row["new_last"][:7] == row["new_month"] and
                max(sc.stamp(row["new_month"]), row["quote_end"]) < row["issue"][:10] <
                row["release"][:10], "Future quote")
    require(set(v["summary"]) == set(v["schedule"]) == set(RULE["modes"]), "Modes")
    tests = months("2023-08", "2025-03")
    for mode, stats in v["summary"].items():
        dates = v["schedule"][mode]
        expected = [m for m in tests if (mode != "regular" or not by_month[m]["early"]) and
                    (mode != "completed" or by_month[m]["complete"])]
        if mode == "locked":
            expected = expected[-RULE["tail"]:]
        require([r["month"] for r in dates] == expected, "Origins")
        for r in dates:
            target = by_month[r["month"]]
            freeze = by_month[expected[0]]["issue"] if mode == "locked" else target["issue"]
            allowed = [b for b in raw if b["release"][:10] < freeze[:10] and
                       (mode != "regular" or not b["early"]) and (mode != "completed" or b["complete"])]
            require(r["cutoff"] == freeze and r["last"] == allowed[-1]["release"] and
                    r["trained"] == (8 if mode == "rolling" else len(allowed)) and
                    r["closed_month"] <= target["new_month"], "Training set")
            if mode != "delayed":
                allowed_month = sc.lag_month(target["new_month"]) if mode == "older" else target["new_month"]
                require(r["closed_month"] == allowed_month, "Price horizon")
        for name in MODELS:
            check_score(stats[name], len(expected))
            close(stats[name]["zero"], stats["zero"]["mae"])
    for name in MODELS:
        for key, n in dict(no_early=18, complete_label=18, split=16, no_q1=14, points=16,
                           first_half=10, last_half=10).items():
            check_score(v["subgroups"][name][key], n)
        for a, b in v["endpoints"][name].values():
            require(a <= b, "Interval summary")
    for name in LAGGED:
        check_score(v["lagged"][name], 19)
    require(v["predictions"] == (sum(len(x) for x in v["schedule"].values())+16*20)*len(MODELS)
            + len(LAGGED)*19, "Replay count")
    post = v["post_replay"]
    for tag in ("all", "same_28"):
        z = post[tag]
        require(z["initial"]["n"] + z["scored"]["n"] == z["n"], "Date coverage")
        close(z["scored"]["corr"], post["affine"]["all"]["corr"])
        close(z["cov"], z["initial"]["within"] + z["scored"]["within"] + z["between"])
    for tag, mode in (("all", "expanding"), ("regular", "regular")):
        fit = post["affine"][tag]
        require(fit["lp_gap"] < 1e-8 and fit["n"] == len(v["schedule"][mode]), "Loss bound")
        for metric in ("mae", "rmse"):
            close(fit["zero_"+metric], v["summary"][mode]["zero"][metric])
            close(fit["zero_"+metric], fit[metric+"_floor"] + fit[metric+"_room"])
            require(fit[metric+"_room"] >= -1e-9, "Feasible zero forecast")
    return v


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    if args.base or args.out:
        require(args.base and args.out, "Use complete inputs")
        report = run(args.base, args.out)
        if args.publish:
            write_json(OUT, report)
        elif OUT.exists():
            require(report["local_sha256"] == read(OUT)["local_sha256"], "Output changed")
    else:
        require(not args.publish, "No raw inputs")
        report = validate(read(OUT))
    print("Dated replay" if args.out else "Portable arithmetic only", report["predictions"])
    for name, r in report["summary"]["expanding"].items():
        print(name, r["n"], round(r["mae"], 4), round(r["augmented"], 4), round(r["against_zero"], 4))


if __name__ == "__main__":
    main()
