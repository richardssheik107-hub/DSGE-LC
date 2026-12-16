"""Nominal yield and CPI comparators for the monthly deterministic discount scale.

The forward CPI experiment uses no data beyond September 2025. The trailing
rule only uses earlier CPI releases. Comparing rates never alters preferences.
"""

import argparse
import json
from collections import defaultdict
from datetime import date
from itertools import product
from math import exp, log
from pathlib import Path
from statistics import fmean, median

from scipy.optimize import brentq

from . import joint_input as joint
from .record import (
    HERE,
    ROOT,
    VERIFY,
    audit,
    check_hashes,
    close,
    digest,
    fingerprints,
    finish,
    mapped,
    months,
    private_directory,
    read,
    require,
    rows,
)

PLAN_FILE = HERE / "rates_scope.json"
PLAN = read(PLAN_FILE)
CHAIN = ROOT / "data/derived/nbs_monthly_chain_2020-01_2026-11.csv"
NBS = ROOT / "data/public_downloads/nbs_monthly_price_indices.csv"
EARLIER = VERIFY / "official_auxiliary_replay_20261210.json"
FILES = [
    *joint.FILES,
    PLAN_FILE,
    Path(__file__).resolve(),
    HERE / "joint_input.py",
    audit("joint_input"),
    EARLIER,
    NBS,
    CHAIN,
]
WINDOW = months(PLAN["first"], PLAN["last"])
TENORS = PLAN["tenors"]
D = "chinabond_mof_govt_yield_daily.csv"
M = "chinabond_govt_yield_monthly.csv"


def replay_curves(directory):
    meta = read(EARLIER)
    hashes = {Path(f["path"]).name: f["sha256"] for f in meta["normalized_files"]}
    daily = rows(directory / D, hashes[D])
    monthly = rows(directory / M, hashes[M])
    # The archived raw query files include out-of-scope dates. Use only in-window rows.
    raw = {}
    verified = {}
    for src in meta["raw_checks"]:
        f = Path(src["raw_file"])
        if f.stem not in {"mof_" + m[:4] for m in WINDOW}:
            continue
        file = directory / f.relative_to("local_only")
        require(digest(file) == src["sha256"] == src["previous_sha256"], "Annual query digest")
        verified[f.name] = src["sha256"]
        for line in read(file)["heList"]:
            day = line["workTime"]
            if day[:7] not in WINDOW:
                continue
            for code, (key, _) in TENORS.items():
                require((day, code) not in raw, "Repeated date")
                raw[day, code] = (float(line[key]), src["sha256"], line["qxmc"])
    grouped = defaultdict(dict)
    for r in daily:
        when, tenor = r["date"], r["tenor"]
        if when[:7] not in WINDOW:
            continue
        val = raw.pop((when, tenor))
        require(
            val == (float(r["yield_pct_pa"]), r["raw_sha256"], r["source_curve_label"])
            and r["unit"] == "percent_per_annum",
            "Rate units or series",
        )
        grouped[when[:7], tenor][when] = val[0]
    require(not raw, "Lost raw dates")
    tab = {(v["month"], v["tenor"]): v for v in monthly if v["month"] in WINDOW}
    require(set(tab) == set(grouped) == set(product(WINDOW, TENORS)), "Date-tenor grid")
    matched = []
    for m, k in product(WINDOW, TENORS):
        r = tab[m, k]
        points = grouped[m, k]
        last = max(points)
        require(
            last == r["last_source_date"]
            and int(r["n_numeric"]) == len(points) == int(r["n_source_dates"])
            and r["month_in_progress"] == "False",
            "Calendar alignment",
        )
        close(points[last], float(r["last_observation"]), 1e-12)
        close(fmean(points.values()), float(r["mean"]), 1e-12)
        require(set(points) == set(grouped[m, "3M"]), "Tenor calendars differ")
        matched.append(
            {
                "month": m,
                "tenor": k,
                "n": len(points),
                "last": last,
                "weekend_dates": sum(date.fromisoformat(d).weekday() >= 5 for d in points),
                "mean_pct": fmean(points.values()),
                "last_pct": points[last],
            }
        )
    return matched, verified


def cpi():
    all_dates = months("2020-01", PLAN["last"])
    items = mapped(
        [
            z
            for z in rows(NBS)
            if z["measure"] == "mom" and z["series"] == "CPI" and z["month"] in all_dates
        ],
        "month",
    )
    chain = mapped(rows(CHAIN), "month")
    out = {}
    prev = 1.0
    for i, m in enumerate(all_dates):
        z = items[m]
        if i:
            prev *= 1 + float(z["rate_pct"]) / 100
        close(prev, float(chain[m]["cpi_chain_2020_01"]), 2e-10)
        out[m] = (prev, z["release_date"])
    return out


def deflation(mode, month, n, last, records):
    dates = list(records)
    i = dates.index(month)
    if mode == "realized":
        if i + n >= len(dates):
            return None, None, None
        end = dates[i + n]
        return records[end][0] / records[month][0], end, records[end][1]
    if mode == "lag12":
        require(i >= 13, "Warm CPI window")
        study = dates[i - 12 : i]
        recent = max(records[k][1] for k in study)
        require(recent < last, "Look-ahead violation")
        factor = records[dates[i - 1]][0] / records[dates[i - 13]][0]
        return factor ** (n / 12), dates[i - 1], recent
    require(mode == "flat", "Unknown price scenario")
    return 1.0, None, None


def gross(y_percent, n, normalization):
    if normalization == "annual_effective":
        return (1 + y_percent / 100) ** (n / 12)
    require(normalization == "simple_prorata", "Normalization")
    return 1 + y_percent / 100 * n / 12


def equivalent(factor, nominal, n):
    require(min(factor, nominal, n) > 0, "Gross rates")
    b = exp((log(factor) - log(nominal)) / n)
    close(b**n * nominal, factor, 1e-13)
    return b


def proxy(rate_rows):
    data = cpi()
    ledger = []
    summaries = []
    for tenor, convention, method in product(TENORS, PLAN["conventions"], PLAN["deflators"]):
        n = TENORS[tenor][1]
        beta = []
        design = {"tenor": tenor, "nominal": convention, "inflation": method}
        for r in rate_rows:
            if r["tenor"] != tenor:
                continue
            factor, end, release = deflation(method, r["month"], n, r["last"], data)
            nominal = gross(r["last_pct"], n, convention)
            b = None
            if factor is not None:
                b = equivalent(factor, nominal, n)
                beta.append(b)
            ledger.append(
                {
                    **design,
                    "month": r["month"],
                    "quote_date": r["last"],
                    "n_months": n,
                    "last_cpi_observation": end,
                    "last_cpi_release": release,
                    "inflation_factor": factor,
                    "nominal_scenario": nominal,
                    "b": b,
                    "annual_real_equiv_pct": 100 * (b**-12 - 1) if b else None,
                }
            )
        require(len(beta) == len(WINDOW) - (n if method == "realized" else 0), "Last usable observation")
        mean = exp(fmean(log(v) for v in beta))
        summaries.append(
            {
                **design,
                "n": len(beta),
                "outside_beta_domain": sum(b >= 1 for b in beta),
                "min_b": min(beta),
                "median_b": median(beta),
                "max_b": max(beta),
                "geometric": mean,
                "annual_real_equiv_pct": 100 * (mean**-12 - 1),
                "no_larger_than_synthetic": sum(b <= joint.BASE.beta for b in beta),
            }
        )
    return ledger, summaries


def ceiling(beta, L, t_required):
    """Strict upper bound on monthly depreciation under the best ramp."""
    require(0 < beta < 1 and L >= 1 and t_required > 0, "Boundary domain")
    return (beta**L / t_required - (1 - beta)) / beta


def critical_beta(delta, L, t_required):
    require(0 < delta < 1 and L > 0 and t_required > 0, "Root domain")
    if delta * t_required >= 1.0:
        return None

    def f(b):
        return b**L - t_required * (1 - b * (1 - delta))

    root = brentq(f, 0.0, 1.0, xtol=1e-15)
    close(ceiling(root, L, t_required), delta, 1e-11)
    return root


def operating_points(folder):
    evidence = joint.verify()
    require(evidence == read(folder / "audit.json"), "Operating bridge")
    file = "联合口径.csv"
    return [
        r
        for r in rows(folder / file, evidence["local_sha256"][file])
        if r["weight"] == "equal_month" and r["period"] == "post_q3"
    ]


def frontier(refs, summaries):
    points = {"synthetic": joint.BASE.beta}
    for s in summaries:
        if s["nominal"] == "annual_effective":
            points["/".join((s["tenor"], s["inflation"]))] = s["geometric"]
    boundaries = []
    scenarios = []
    for row, L, mode, curvature in product(
        refs, (14, 17), ("survey_high", "capacity_limit"), ("base", "infinite_limit")
    ):
        p, m = float(row["P"]), float(row["M"])
        u = float(row["u_high"]) if mode == "survey_high" else 1.0
        scale = 1 + 1 / joint.NU if curvature == "base" else 1.0
        need = scale * float(row["A_low"]) / (u * (p - m))
        require(need > 0, "Resource deficit already present")
        label = {
            "investment": row["investment_basis"],
            "capacity": row["capacity_basis"],
            "L": L,
            "utilization": mode,
            "nu": curvature,
            "T_needed": need,
        }
        for dep in joint.PLAN["exit"]:
            delta = joint.investment.CHOICES["depreciation"][dep]
            required = critical_beta(delta, L, need)
            boundaries.append(
                {
                    **label,
                    "exit": dep,
                    "monthly": delta,
                    "infimum_beta": required,
                    "supremum_annual_real_pct": None if required is None else 100 * (required**-12 - 1),
                }
            )
        for key, b in points.items():
            cap = ceiling(b, L, need) if b < 1 else None
            flags = {}
            for dep in joint.PLAN["exit"]:
                delta = joint.investment.CHOICES["depreciation"][dep]
                flags[dep] = None if cap is None else cap > delta
                if cap is not None:
                    require(flags[dep] == (b**L / (1 - b * (1 - delta)) > need), "Depreciation inequality")
            scenarios.append(
                {
                    **label,
                    "comparator": key,
                    "beta": b,
                    "max_monthly_exit_exclusive": cap,
                    "min_mean_life_years": 1 / (12 * cap) if cap is not None and cap > 0 else None,
                    **flags,
                }
            )
    return boundaries, scenarios


def focus(data):
    return [
        r
        for r in data
        if r["investment"] == "cumulative_transfers"
        and r["L"] == 14
        and r["utilization"] == "survey_high"
        and r["nu"] == "base"
    ]


def compute(sources, bridge, out):
    folder = private_directory(out)
    quotes, hashes = replay_curves(sources)
    records, proxies = proxy(quotes)
    refs = operating_points(bridge)
    require(len(refs) == 4, "Full cross")
    bounds, scenarios = frontier(refs, proxies)
    x = focus(scenarios)
    credible = [r for r in x if r["capacity"] == "design_t_per_year"]
    require(len(credible) == 10 and len(x) == 20, "Rate scope")
    audit_data = {
        "sha256_lf": fingerprints(FILES),
        "spec": PLAN,
        "raw_sources": hashes,
        "unique_reference_dates": sum(q["n"] for q in quotes if q["tenor"] == "3M"),
        "unique_weekend_dates": sum(q["weekend_dates"] for q in quotes if q["tenor"] == "3M"),
        "monthly_cells": len(quotes),
        "synthetic_monthly_beta": joint.BASE.beta,
        "synthetic_annual_rate_pct": 100 * (joint.BASE.beta**-12 - 1),
        "designs": proxies,
        "necessary_bounds": len(bounds),
        "comparisons": len(scenarios),
        "examples": [{k: v for k, v in r.items() if k != "T_needed"} for r in x],
        "boundary_examples": [{k: v for k, v in r.items() if k != "T_needed"} for r in focus(bounds)],
        "no_parameter_estimate": True,
        "changed_baseline": False,
        "interpretation": "These are horizon-equivalent illustrative rates, not traded one-month real prices or a preference estimate. Opening month, full utilization and curvature limits are unverified assumptions. A true flag says strictly positive room is possible at the favorable boundary only. Deterministic stationarity is a sensitivity exercise, not a description of the historical path.",
    }
    return finish(
        folder,
        audit_data,
        {
            "国债逐月对账.csv": quotes,
            "逐月期限折算.csv": records,
            "实际回报情景.csv": proxies,
            "折现临界值.csv": bounds,
            "退出率临界值.csv": scenarios,
        },
    )


def verify():
    report = read(audit("rates"))
    check_hashes(report, FILES)
    require(report["spec"] == PLAN and len(report["raw_sources"]) == 4, "Annual source")
    require(
        report["monthly_cells"] == 105
        and report["unique_reference_dates"] == 733
        and len(report["designs"]) == 18
        and report["necessary_bounds"] == 128
        and report["comparisons"] == 320,
        "Grid",
    )
    for a in report["designs"]:
        close(a["annual_real_equiv_pct"], 100 * (a["geometric"] ** -12 - 1), 1e-10)
        require(a["n"] == 35 - (TENORS[a["tenor"]][1] if a["inflation"] == "realized" else 0), "Timing")
    require(report["no_parameter_estimate"] and not report["changed_baseline"], "Scope")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("sources", "bridge", "out"):
        cli.add_argument("--" + k, type=Path)
    a = cli.parse_args()
    paths = [a.sources, a.bridge, a.out]
    require(all(paths) or not any(paths), "Local paths")
    r = compute(*paths) if all(paths) else verify()
    print(
        json.dumps(
            {
                k: r[k]
                for k in (
                    "unique_reference_dates",
                    "monthly_cells",
                    "synthetic_annual_rate_pct",
                    "comparisons",
                )
            }
        )
    )
