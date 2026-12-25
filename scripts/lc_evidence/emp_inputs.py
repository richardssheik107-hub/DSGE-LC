"""Retrospective comparison of cost and downstream signals, after quote controls."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import emp_inputs_panel as panel
from .record import (VERIFY, check_hashes, fingerprints, finish, months, private_directory,
                     require, write_json)

PLAN = panel.PLAN
OUT = VERIFY / panel.DESIGN.name
FILES = [*panel.FILES, Path(__file__).resolve()]
SCOPES = list(PLAN["signals"])
COST_SIGNALS = ["cost_sc", "cost_mica", "cost_gap"]
QUOTES = ["p", "ore", "mica"]


def changes(data, scope, view):
    keys = months(*PLAN[scope])
    rows = [a for a in data if a["month"] in keys]
    require([r["month"] for r in rows] == keys and view in PLAN["views"], "Monthly levels")
    def col(k):
        return np.array([float(r[k]) for r in rows])
    unit = col("days") if view == "per_day" else 1.
    cpi = col("cpi") if view != "nominal" else 1.
    ore = col("sc6_cny_t")
    if view in ("fred_mean_product", "cfets_mean_product"):
        fx = "cfets" if view == "cfets_mean_product" else "usd_cny_fred_exchus_monthly_avg"
        ore = col("sc6_cif_usd_t") * col(fx)
    sc, mi, br = [col("lc_output_" + k + "_t") for k in ("spodumene", "lepidolite", "brine")]
    levels = dict(p=col("lc_spot_cny_t") / cpi, q=(sc+mi+br) / unit,
                  rel=sc/(mi+br), sc_mica=sc/mi,
                  lfp=col("lfp_t") / unit, install=col("battery_install_gwh") / unit,
                  ore=ore / cpi)
    if scope == "cost":
        suffix = "_last_cny_t" if view == "last" else "_cny_t"
        cs, cm = [col("cost_"+k+suffix) for k in ("spodumene", "lepidolite")]
        levels.update(cost_sc=cs/cpi, cost_mica=cm/cpi, cost_gap=cs/cm, mica=col("mica_cny_t")/cpi)
    require(all((np.isfinite(v) & (v > 0)).all() for v in levels.values()), "Missing level")
    return keys[1:], {k: np.diff(np.log(v)) for k, v in levels.items()}


def controls(scope, y, x):
    cols = [] if x == "ore" else ["ore"]
    if scope == "cost":
        cols.append("mica")
    if y != "p":
        cols.append("p")
    return cols


def design(a, idx, terms):
    return np.column_stack([np.ones(len(idx)), *[a[k][idx] for k in terms]])


def fit(X, y):
    coef, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    require(rank == X.shape[1] and len(X) > rank, "Regression rank")
    return coef


def association(x, y, Z):
    both = np.column_stack((x, y))
    centered = both - both.mean(axis=0)
    stripped = both - Z @ fit(Z, both)
    def corr(z):
        d = np.linalg.norm(z, axis=0)
        require(d.min() > 1.e-12, "No independent variation")
        return float(np.dot(z[:, 0], z[:, 1]) / np.prod(d))
    return corr(centered), corr(stripped)


def event_samples(n):
    ids = np.arange(n)
    yield "full", 0, ids
    yield "early", 0, ids[:n//2]
    yield "late", 0, ids[n//2:]
    # Removing level j removes changes ending at j and at j+1, without joining gaps.
    for j in range(n+1):
        yield "drop_"+str(j), 0, ids[(ids != j-1) & (ids != j)]
    shifts = PLAN["common_lags"]
    common = ids[max(shifts):n+min(shifts)]
    for lag in shifts:
        yield "timing", lag, common


def serial_links(a, key):
    y, x = key["target"], key["signal"]
    cols = controls(key["sample"], y, x)
    stats = []
    for sample, lag, idx in event_samples(len(a[y])):
        j = idx - lag
        raw, partial = association(a[x][j], a[y][idx], design(a, j, cols))
        stats.append(dict(**key, cut=sample, lag=lag, n=len(idx), raw=raw, partial=partial))
    return stats


def profile(a, view):
    """Use matched dates when comparing current and previous quotes together."""
    table = []
    for term in COST_SIGNALS:
        for label, current, prior in (("spot", ["p"], []), ("ores", ["ore", "mica"], []),
                                      ("all", QUOTES, []), ("match_current", QUOTES, []),
                                      ("match_lag", [], QUOTES), ("match_both", QUOTES, QUOTES)):
            idx = np.arange(int(label.startswith("match_")), len(a[term]))
            x = np.column_stack((design(a, idx, current), design(a, idx - 1, prior)[:, 1:]))
            y = a[term][idx]
            e = y - x @ fit(x, y)
            table.append(dict(view=view, signal=term, quotes=label, n=len(idx), k=x.shape[1],
                              r2=float(1.-e.var()/y.var()), sd=float(y.std(ddof=1)),
                              residual_sd=float(e.std(ddof=1)), condition=float(np.linalg.cond(x))))
    return table


def ordered_scores(a, dates, delay, key):
    """Pseudo-replay with revised history. The information cutoff is a calendar rule."""
    scope, y, x = key["sample"], key["target"], key["signal"]
    cols = [y, *controls(scope, y, x)]
    start, end = PLAN["scores"][scope]
    records = []
    for t, date in enumerate(dates):
        if not start <= date <= end:
            continue
        cutoff = t - delay
        train = np.arange(delay, cutoff+1)
        target = a[y][train]
        results = {}
        for label, terms in (("baseline", cols), ("added", [*cols, x])):
            X = design(a, train-delay, terms)
            predictors = design(a, [cutoff], terms)
            results[label] = float((predictors @ fit(X, target))[0])
        records.append(dict(**key, delay=delay, target_date=date, cutoff=dates[cutoff],
                            train=len(train), actual=float(a[y][t]), **results))
    return records


def score_summary(records):
    y, b, z = np.array([[r[k] for r in records] for k in ("actual", "baseline", "added")])
    # Each deletion removes a scored target only. All training sets stay fixed.
    errors = np.abs(np.stack((b-y, z-y, y)))
    mse = (errors**2).mean(axis=1)
    mae = errors.mean(axis=1)
    def worst_deletion(g):
        return float((g.sum()-g.min())/(len(g)-1))
    return dict(n=len(y), baseline_mae=float(mae[0]), added_mae=float(mae[1]),
                zero_mae=float(mae[2]), baseline_rmse=float(np.sqrt(mse[0])),
                added_rmse=float(np.sqrt(mse[1])), zero_rmse=float(np.sqrt(mse[2])),
                max_drop_mae_change=worst_deletion(errors[1]-errors[0]),
                max_drop_mse_change=worst_deletion(errors[1]**2-errors[0]**2))


def improves(z):
    return (z["added_mae"] < z["baseline_mae"] and z["added_rmse"] < z["baseline_rmse"]
            and z["max_drop_mae_change"] < 0. and z["max_drop_mse_change"] < 0.)


def analyze(data):
    moments, fits, errors, summary = [], [], [], []
    for view in PLAN["views"]:
        for scope in SCOPES:
            dates, a = changes(data, scope, view)
            if scope == "cost":
                fits.extend(profile(a, view))
            for y in PLAN["targets"]:
                for x in PLAN["signals"][scope]:
                    key = dict(view=view, sample=scope, target=y, signal=x)
                    moments.extend(serial_links(a, key))
                    for h in PLAN["delays"]:
                        records = ordered_scores(a, dates, h, key)
                        errors.extend(records)
                        summary.append(dict(**key, delay=h, **score_summary(records)))
    return {"inputs.csv": data, "quotes.csv": fits, "links.csv": moments,
            "errors.csv": errors, "scores.csv": summary}


def publish(tables):
    """Expose aggregate scores and timing diagnostics, never licensed panel rows."""
    cases = []
    for scope in SCOPES:
        for y in PLAN["targets"]:
            for x in PLAN["signals"][scope]:
                def match(r):
                    return (r["sample"], r["target"], r["signal"]) == (scope, y, x)
                signals = [r for r in tables["links.csv"] if match(r)]
                full = [r for r in signals if r["cut"] == "full"]
                ordered = [r for r in signals if r["view"] == "main" and r["cut"] == "timing"]
                halves = [r for r in signals if r["view"] == "main" and r["cut"] in ("early", "late")]
                drop = [r for r in signals if r["view"] == "main" and r["cut"].startswith("drop_")]
                all_scores = [r for r in tables["scores.csv"] if match(r)]
                main = [r for r in all_scores if r["view"] == "main"]
                stable = [view for view in PLAN["views"]
                          if all(improves(z) for z in all_scores if z["view"] == view)]
                cases.append(dict(sample=scope, target=y, signal=x, n=full[0]["n"],
                                  full=[[a["raw"], a["partial"]] for a in full],
                                  halves=[[a["raw"], a["partial"]] for a in halves],
                                  lag_n=ordered[0]["n"],
                                  lags=[[a["raw"], a["partial"]] for a in ordered],
                                  deletion=[[f(r[k] for r in drop) for f in (min, max)]
                                            for k in ("raw", "partial")],
                                  scored=[[r["baseline_mae"], r["added_mae"], r["zero_mae"],
                                           r["baseline_rmse"], r["added_rmse"], r["zero_rmse"],
                                           r["max_drop_mae_change"], r["max_drop_mse_change"]]
                                          for r in main],
                                  improved=stable))
    def rounded(obj):
        if isinstance(obj, dict):
            return {k: rounded(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [rounded(v) for v in obj]
        return round(obj, 10) if isinstance(obj, float) else obj
    return rounded(dict(cases=cases, costs=[r for r in tables["quotes.csv"] if r["view"] == "main"],
                        rows={name: len(tab) for name, tab in tables.items()}))


def run(books, fx, out):
    out = private_directory(out)
    data, sources = panel.assemble(books, fx)
    tables = analyze(data)
    audit = dict(sha256_lf=fingerprints(FILES), plan=PLAN, sources=sources,
                 use="revised historical diagnostics only", **publish(tables))
    return finish(out, audit, tables)


def validate(v):
    check_hashes(v, FILES)
    require(v["plan"] == PLAN, "Measurement design")
    expected = [(s, y, x) for s in SCOPES for y in PLAN["targets"] for x in PLAN["signals"][s]]
    require([(r["sample"], r["target"], r["signal"]) for r in v["cases"]] == expected,
            "Complete observation comparisons")
    require(len(v["costs"]) == 18 and set(v["rows"]) == set(v["local_sha256"]), "Registered outputs")
    return v


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--books", type=Path, required=True)
    p.add_argument("--fx", type=Path, default=panel.FX)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--publish", action="store_true")
    args = p.parse_args()
    report = validate(run(args.books, args.fx, args.out))
    if args.publish:
        write_json(OUT, report)
    print("Retrospective panel and diagnostics", report["rows"])
