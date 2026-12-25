"""Exploratory follow-up. Run against the exact saved monthly table from emp_ore."""

import argparse
from pathlib import Path

import numpy as np

from .emp_ore import FILES, LAGS, RECENT, E, calendar_shift, growth, pair, predictors, sample
from .emp_ore_data import REGISTRY
from .emp_ore_scope import EXTRACT, compare
from .record import (ROOT, check_hashes, digest, fingerprints, finish, mapped, months, private_directory,
                     read, require, rows)

ADD = ROOT / "references/lc_evidence_emp_ore_extra_20261225.json"
DEP = [*FILES, ADD, Path(__file__), *EXTRACT]


def shape(lo, hi, q, dates, qhalf, width):
    lo, hi = lo * (1. - width), hi * (1. + width)
    require(np.min(lo) > 0 and np.all(hi >= lo), "Positive input bounds")
    checks = []
    for i, m in enumerate(dates):
        for j, t in enumerate(dates):
            if i == j:
                continue
            scale = max(1., np.max(hi[i] / lo[j]))
            gap = max(0., (q[i] - qhalf - scale * (q[j] + qhalf)) / (q[i] + scale * q[j]))
            mono = bool(np.all(hi[i] <= lo[j]) and q[i] - qhalf > q[j] + qhalf)
            checks.append(dict(high=m, low=t, max_ratio=scale, gap=gap, order_violation=int(mono)))
    return checks


def shapes(d):
    table, summary = [], []
    for dates in (RECENT, RECENT + ["2026-07"]):
        for lag in range(4):
            a, b, y = predictors(d, dates, lag)
            for uncertainty in (0., .05):
                rows_ = shape(a, b, y, dates, E["q_half"], uncertainty)
                best = max(rows_, key=lambda r: r["gap"])
                label = dict(last=dates[-1], max_lag=lag, stress=uncertainty)
                table.extend({**label, **r} for r in rows_)
                summary.append(dict(**label, pairs=len(rows_), order=sum(r["order_violation"] for r in rows_),
                                    violations=sum(bool(r["gap"] > 1.e-10) for r in rows_), floor=best["gap"],
                                    high=best["high"] if best["gap"] else None,
                                    low=best["low"] if best["gap"] else None))
    return summary, table


def correlation(data, affected):
    z = np.array(data, dtype=float)
    values = [pair(z[[i for i, months_ in enumerate(affected) if m not in months_]])[0]
              for m in sorted(set.union(*affected))]
    return dict(n=len(data), raw=pair(z[:, :2])[0], adjusted=pair(z)[0],
                drop_low=min(values), drop_high=max(values))


def mine_comparison(d):
    table = []
    for group in ["all", "quotes", "plans"]:
        dates = [m for m in sample("route", "base") if
                 (group != "quotes" or m <= "2025-09") and (group != "plans" or m >= "2024-07")]
        for lag in LAGS:
            variables = {k: [] for k in ("relative", "relative_rate", "sc", "mica", "cross_sc", "cross_mica")}
            affected = []
            for m in dates:
                a = calendar_shift(m, lag)
                prev = calendar_shift(m, 1)
                touch = {m, a}
                sc, mi = growth(d, "mine", a), growth(d, "mine_mica", a)
                sc_y, mi_y = growth(d, "th_sc", m), growth(d, "th_mica", m)
                rate = growth(d, "rate", m) - growth(d, "rate_mica", m)
                controls = [growth(d, "conc", a)]
                if group == "quotes":
                    dev = (growth(d, "sc6", prev) + growth(d, "cpi", prev)
                           - growth(d, "mica_price", prev))
                    controls.extend([dev, growth(d, "spot", prev), growth(d, "lfp", m)])
                    touch.add(prev)
                if group == "plans":
                    controls.extend([growth(d, "national_plan", m), growth(d, "real10", m)])
                affected.append(touch.union(calendar_shift(t, 1) for t in touch))
                for name, y, x in (("relative", sc_y - mi_y, sc - mi), ("relative_rate", rate, sc - mi),
                                   ("sc", sc_y, sc), ("mica", mi_y, mi), ("cross_sc", sc_y, mi),
                                   ("cross_mica", mi_y, sc)):
                    variables[name].append([y, x, *controls])
            for name, data in variables.items():
                table.append(dict(group=group, lag=lag, target=name, **correlation(data, affected)))
    return table


def winter(d):
    table = []
    for source in ("smm_lce_t", "mine"):
        for y in ("th_sc", "th_rel", "rate", "national_plan"):
            for variant in ("all", "daily", "omit_Q1", "plan_only", "price_only"):
                z, touch = [], []
                for m in RECENT:
                    if variant == "omit_Q1" and m[5:] in ("01", "02", "03"):
                        continue
                    daily = variant == "daily"
                    if y == "national_plan" and variant in ("plan_only", "price_only"):
                        break
                    values = [growth(d, y, m, daily), growth(d, source, m, daily)]
                    if variant != "plan_only":
                        values.append(growth(d, "real10", m))
                    if variant != "price_only" and y != "national_plan":
                        values.append(growth(d, "national_plan", m, daily))
                    z.append(values)
                    touch.append({m, calendar_shift(m, 1)})
                if z:
                    table.append(dict(source=source, target=y, variant=variant, **correlation(z, touch)))
    return table


def common_clock(d, times):
    ids = {m for m in months("2024-07", "2026-06") if
           all(d[calendar_shift(m, k)]["tax"] == d[m]["tax"] for k in range(4))}
    result = []
    for lag in range(3):
        sub = [r for r in times if r["month"] in ids and int(r["lag"]) == lag]
        require(len(sub) == len(ids), "Common clock")
        result.append(dict(lag=lag, n=len(sub), before_day=sum(int(r["before_day"]) for r in sub),
                           before_plan=sum(int(r["before_plan"]) for r in sub)))
    return result


def run(base, source, out):
    out = private_directory(out)
    audit = read(source / "audit.json")
    check_hashes(audit, FILES)
    require(digest(REGISTRY, True) == read(ADD)["primary_lf"], "Design revision")
    panel = mapped(rows(source / "aligned.csv", audit["local_sha256"]["aligned.csv"]), "month")
    scope, new_sources, broad, splits = compare(base, panel)
    clock = common_clock(panel, rows(source / "timing.csv", audit["local_sha256"]["timing.csv"]))
    shape_info, shape_rows = shapes(panel)
    matches, winter_rows = mine_comparison(panel), winter(panel)
    brief = dict(sha256_lf=fingerprints(DEP), upstream=audit["local_sha256"]["aligned.csv"],
                 shape=shape_info, clocks=clock, coverage_check=scope,
                 relative=[r for r in matches if r["target"] in ("relative", "relative_rate")],
                 winter=[r for r in winter_rows if r["source"] == "smm_lce_t"])
    return finish(out, brief, {"pairs.csv": shape_rows, "domestic.csv": matches, "winter.csv": winter_rows,
                               "scope.csv": new_sources, "alternatives.csv": broad, "split.csv": splits})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    print(run(args.base, args.source, args.out)["clocks"])
