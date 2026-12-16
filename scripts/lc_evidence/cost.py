"""Compare partial operating inputs and independent procurement on their native frequencies."""

import argparse
import json
from collections import defaultdict
from itertools import pairwise
from math import expm1, fsum, log
from pathlib import Path
from statistics import fmean, median

from .record import (
    HERE,
    ROOT,
    audit,
    check_hashes,
    close,
    doc,
    fingerprints,
    finish,
    intake,
    mapped,
    measurement,
    months,
    private_directory,
    read,
    require,
    rows,
)

DESIGN = HERE / "cost_scope.json"
PLAN = read(DESIGN)
MATERIALS = ROOT / "scripts/lc_phase1/ash_comparison.json"
Q = read(MATERIALS)["per_tonne"]
NAMES = PLAN["contrasts"]
TOL = PLAN["numerical_zero"]
FILES = [
    Path(__file__).resolve(),
    DESIGN,
    MATERIALS,
    *(
        doc(k)
        for k in (
            "ash_comparison",
            "intake",
            "measurement",
            "sichuan_acid",
            "power_supply",
            "mofcom",
            "firm_cost_extra",
        )
    ),
]


def sign(x):
    return int(x > TOL) - int(x < -TOL)


def dated(table):
    return mapped(table, "month")


def private(home):
    # Byte-match the source extracts. Independently recover the previous four-input levels.
    ledger = dated(measurement(home, "联合观察月表.csv"))
    design = mapped(measurement(home, "安居投入.csv"), "item")
    for name, amt in Q.items():
        r = design[name]
        require(r["source"] == "TQ_EIA", "Design provenance")
        close(amt, float(r["annual_qty"]) / float(r["annual_product_t"]))
    ctx = dated(intake(home, "monthly_context.csv"))
    fn = "平段按执行日数加权_分电网.csv"
    tariffs = rows(home / "补采_供电/核验_正式" / fn, read(doc("power_supply"))["local_sha256"][fn])
    sc = {t: dated([r for r in tariffs if r["table"] == t]) for t in ("1", "2")}
    acid = dated(
        rows(
            home / "补采_四川硫酸/数据表/四川98%硫酸逐月核对.csv", read(doc("sichuan_acid"))["local_sha256"]
        )
    )
    fn = "商务部月内均价与月末周价.csv"
    weekly = dated(rows(home / "商务部周度化工核验/结果" / fn, read(doc("mofcom"))["local_sha256"][fn]))
    fn = "四项投入月表_仅本地.csv"
    prev = mapped(
        rows(
            home / "商务部周度化工核验/四项投入对照" / fn, read(doc("ash_comparison"))["local_sha256"][fn]
        ),
        "所属月",
    )
    calendar = months(*PLAN["window"])
    for x in (ledger, weekly, prev, *sc.values()):
        require(list(x) == calendar, "Monthly calendar")
    out = []
    for m in calendar:
        b = ledger[m]
        p = acid[m]
        power = [sc[t][m]["SC_flat_cny_kwh"] for t in sc]
        require(bool(power[0]) == bool(power[1]) == bool(ctx[m]["grid_sc_flat_cny_kwh"]), "SC gap")
        if power[0]:
            close(float(power[0]), float(ctx[m]["grid_sc_flat_cny_kwh"]))
        close(float(p["acid98_cny_t"]), float(ctx[m]["acid98_cny_t"]))
        require(b["basket"] == "" if int(b["n_dekads"]) != 3 else b["basket"] != "", "NBS gap")
        r = dict(
            month=m,
            cpi=float(b["cpi"]),
            ore=Q["矿石干重"] * float(b["sc6_cny"]),
            naoh=float(b["naoh"]) if b["naoh"] else None,
            acid=float(b["acid"]) if b["acid"] else None,
            local_acid=Q["浓硫酸"] * float(p["acid98_cny_t"]),
            ash=Q["纯碱"] * float(weekly[m]["ash_mean"]),
            ash_last=Q["纯碱"] * float(weekly[m]["ash_last"]),
            flat=Q["电"] * float(power[0]) if power[0] else None,
            flat_alt=Q["电"] * float(power[1]) if power[1] else None,
            acid_flag=p["mom_status"],
            acid_asof=p["as_of"],
            published=p["published"],
            complete_dekads=int(b["n_dekads"]) == 3,
            available_grid=bool(power[0]),
            **dict.fromkeys(NAMES),
        )
        if b["basket"]:
            close(float(b["basket"]), r["ore"] + r["naoh"] + r["acid"])
            r["national4"] = float(b["basket"]) + r["ash"]
            close(r["national4"], float(prev[m]["加纯碱月均_元每吨LC"]))
            r["sichuan4"] = r["national4"] - r["acid"] + r["local_acid"]
            if r["available_grid"]:
                r.update(
                    national5=r["national4"] + r["flat"],
                    sichuan5=r["sichuan4"] + r["flat"],
                    alternative5=r["sichuan4"] + r["flat_alt"],
                    last_friday5=r["sichuan4"] - r["ash"] + r["ash_last"] + r["flat"],
                )
                require(min(r[k] for k in NAMES) > 0 and r["cpi"] > 0, "Cost level")
        out.append(r)
    return out


def change(a, b):
    ratio = b["cpi"] / a["cpi"]
    # Terminal-month yuan. The CPI difference must also be applied to the omitted gas term.
    parts = {k: b[k] - ratio * a[k] for k in ("ore", "naoh", "local_acid", "ash", "flat")}
    total = fsum(parts.values())
    close(total, b["sichuan5"] - ratio * a["sichuan5"])
    gas = -total / Q["天然气"]
    close(total + gas * Q["天然气"], 0.0)
    growth = {k: log(b[k] / (ratio * a[k])) for k in NAMES}
    close(growth["sichuan5"], log(1.0 + total / (a["sichuan5"] * ratio)))
    partial = total - parts["ore"]
    return dict(
        start=a["month"],
        end=b["month"],
        span=len(months(a["month"], b["month"])) - 1,
        printed_acid_review="review" in (a["acid_flag"], b["acid_flag"]),
        **{k + "_dlog": v for k, v in growth.items()},
        **{k + "_real_cny": v for k, v in parts.items()},
        nonore_real_cny=partial,
        change_real_cny=total,
        gas_break_even_real_cny_m3=gas,
        direction_differs_from_ore=sign(total) * sign(parts["ore"]) < 0,
        signed_difference_pp=100 * (expm1(growth["sichuan5"]) - expm1(growth["national4"])),
        gross_nonore=sum(map(abs, parts.values())) - abs(parts["ore"]),
    )


def contrasts(deltas):
    def compare(x, y):
        gx, gy = x + "_dlog", y + "_dlog"
        ppgap = [100 * abs(expm1(z[gx]) - expm1(z[gy])) for z in deltas]
        return {
            "opposite": sum(sign(z[gx]) * sign(z[gy]) < 0 for z in deltas),
            "median_abs_gap_pp": round(median(ppgap), 6),
            "max_abs_gap_pp": round(max(ppgap), 6),
        }

    nonore_gross = fsum(z["gross_nonore"] for z in deltas)
    ore_gross = fsum(abs(z["ore_real_cny"]) for z in deltas)
    return {
        "n": len(deltas),
        "comparisons": {
            x + "_to_" + y: compare(x, y)
            for x, y in [
                ("national4", "sichuan4"),
                ("national4", "national5"),
                ("national4", "sichuan5"),
                ("sichuan5", "alternative5"),
                ("sichuan5", "last_friday5"),
            ]
        },
        "opposite_to_ore": sum(z["direction_differs_from_ore"] for z in deltas),
        "nonore_opposite_to_ore": sum(
            sign(z["nonore_real_cny"]) * sign(z["ore_real_cny"]) < 0 for z in deltas
        ),
        "ore_fraction_absolute_component_changes": round(ore_gross / (ore_gross + nonore_gross), 6),
        "gas_offset_count_at_most_cny_per_m3": {
            str(step): sum(abs(z["gas_break_even_real_cny_m3"]) <= step + TOL for z in deltas)
            for step in PLAN["price_steps"]
        },
    }


def market_days(daily):
    data = defaultdict(list)
    dated = mapped(daily, "date")
    for date, r in dated.items():
        require(r["month"] == date[:7], "Calendar mismatch")
        if r["sc6_cny"]:
            x = float(r["sc6_usd"]) * float(r["cny_per_usd"])
            close(x, float(r["sc6_cny"]))
            require(x > 0, "Daily valuation")
            data[date[:7]].append(x)
        else:
            require(not r["sc6_usd"] or not r["cny_per_usd"], "Omitted paired quote")
    return data


def six_months(history, period, lag):
    base = 6 * (int(period[-1]) - 1) + int(period[:4]) * 12 - lag
    window = [f"{i // 12:04}-{i % 12 + 1:02}" for i in range(base, base + 6)]
    if not all(history.get(m) for m in window):
        return None
    days = [value for m in window for value in history[m]]
    grade = PLAN["separate_ore_check"]["SC6_grade"]
    return {
        "first_month": window[0],
        "last_month": window[-1],
        "days": len(days),
        "month_equal": fmean(fmean(history[m]) for m in window) / grade,
        "day_equal": fmean(days) / grade,
    }


def ore_comparison(home, monthly):
    file = "赣锋辉石半年均价.csv"
    company = rows(
        home / "补采_企业成本" / file, read(doc("firm_cost_extra"))["local_tables"][file]["sha256"]
    )
    data = measurement(home, "daily_local.csv", "计算结果")
    history = market_days(data)
    for r in monthly:
        close(fmean(history[r["month"]]) * Q["矿石干重"], r["ore"])
    plan = PLAN["separate_ore_check"]
    results = []
    for row in company:
        require(
            int(row["年"]) <= plan["end_year"] and row["单位"] == "元/折氧化锂吨", "Procurement denominator"
        )
        for half, tag in enumerate(("上半年", "下半年"), start=1):
            h = row["年"] + "H" + str(half)
            actual = float(row[tag])
            for lag in plan["lag_months"]:
                level = six_months(history, h, lag)
                if level is None:
                    continue
                for w in plan["aggregation"]:
                    x = level[w]
                    results.append(
                        {
                            "period": h,
                            "lag": lag,
                            "weight": w,
                            "issuer_cost": actual,
                            "sc6_per_lithia_t": x,
                            "ratio": actual / x,
                            "issuer_dlog": None,
                            "quote_dlog": None,
                            "dlog_gap": None,
                            "opposite": None,
                            "source": row["来源"],
                            "page": row["页码"],
                            "first": level["first_month"],
                            "last": level["last_month"],
                            "days": level["days"],
                        }
                    )
    stats = {}
    common = set.intersection(
        *[
            {v["period"] for v in results if (v["lag"], v["weight"]) == (k, w)}
            for k in plan["lag_months"]
            for w in plan["aggregation"]
        ]
    )
    require(
        common == {f"{i}H{j}" for i in range(2020, 2025) for j in (1, 2)} - {"2020H1"}, "Common support"
    )
    for k in plan["lag_months"]:
        for w in plan["aggregation"]:
            points = [v for v in results if (v["lag"], v["weight"]) == (k, w)]
            for a, b in pairwise(points):
                require(
                    int(b["period"][:4]) * 2 + int(b["period"][-1])
                    == int(a["period"][:4]) * 2 + int(a["period"][-1]) + 1,
                    "Consecutive halves",
                )
                u = log(b["issuer_cost"] / a["issuer_cost"])
                q = log(b["sc6_per_lithia_t"] / a["sc6_per_lithia_t"])
                close(u - q, log(b["ratio"] / a["ratio"]))
                b.update(issuer_dlog=u, quote_dlog=q, dlog_gap=u - q, opposite=sign(u) * sign(q) < 0)
            levels = [v for v in points if v["period"] in common]
            # Both dates must be common, including the first date in a difference.
            delta = levels[1:]
            ratios = [r["ratio"] for r in levels]
            stats[f"{w}_lag{k}"] = {
                "levels_available": len(points),
                "all_adjacent_changes": len(points) - 1,
                "all_adjacent_opposite": sum(r["opposite"] for r in points[1:]),
                "minimum_symmetric_factor_for_constant_link": round((max(ratios) / min(ratios)) ** 0.5, 5),
                "minimum_factor_even_dropping_any_one_level": round(
                    min(
                        (max(s) / min(s)) ** 0.5
                        for s in (ratios[:i] + ratios[i + 1 :] for i in range(len(ratios)))
                    ),
                    5,
                ),
                "common_levels": len(levels),
                "changes": len(delta),
                "opposite": sum(r["opposite"] for r in delta),
                "max_to_min_procurement_to_market_ratio": round(max(ratios) / min(ratios), 4),
                "median_abs_log_change_error": round(median(abs(x["dlog_gap"]) for x in delta), 6),
            }
    return results, {
        "currency_pairs": sum(map(len, history.values())),
        "unmatched_or_empty": len(data) - sum(map(len, history.values())),
        "years": [2020, 2024],
        "half_years": len(company) * 2,
        "ratio_is_constant_assumed": False,
        "common_start": min(common),
        "cases": stats,
    }


def compute(home, out):
    directory = private_directory(out)
    values = private(home)
    complete = [v for v in values if v["sichuan5"] is not None]
    delta = [change(a, b) for a, b in pairwise(complete)]
    adjacent = [r for r in delta if r["span"] == 1]
    clean = [r for r in adjacent if not r["printed_acid_review"]]
    comp, ore = ore_comparison(home, values)
    report = {
        "sha256_lf": fingerprints(FILES),
        "window": PLAN["window"],
        "levels": len(complete),
        "missing_nbs": [r["month"] for r in values if not r["complete_dekads"]],
        "missing_sc": [r["month"] for r in values if not r["available_grid"]],
        "longer_gaps": [
            {"start": z["start"], "end": z["end"], "span": z["span"]} for z in delta if z["span"] > 1
        ],
        "adjacent": contrasts(adjacent),
        "adjacent_without_acid_review": contrasts(clean),
        "procurement": ore,
        "interpretation": "Gross movement is a sum of absolute changes by component, not variance or causal attribution. Gas thresholds are sensitivities. Product grade, taxes, freight, tariff, contract and inventory vintage differ.",
        "plant_cost_verified": False,
        "available_in_real_time": False,
        "structural_shock_series": False,
        "used_to_fit_model": False,
        "local_replay": "python -m scripts.lc_evidence.cost --home HOME --out NEW",
    }
    return finish(
        directory,
        report,
        {"五项水平.csv": values, "五项变化与气价临界值.csv": delta, "赣锋半年对照.csv": comp},
    )


def verify():
    record = read(audit("cost"))
    check_hashes(record, FILES)
    require(
        record["adjacent"]["n"] + len(record["longer_gaps"]) == record["levels"] - 1, "Endpoint accounting"
    )
    require(
        record["levels"] + len(set(record["missing_nbs"] + record["missing_sc"]))
        == len(months(*PLAN["window"])),
        "Coverage",
    )
    require(
        not any(
            record[k]
            for k in (
                "plant_cost_verified",
                "used_to_fit_model",
                "available_in_real_time",
                "structural_shock_series",
            )
        ),
        "Scope",
    )
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path)
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    require((a.home is None) == (a.out is None), "Pass both paths or neither")
    r = verify() if not a.home else compute(a.home, a.out)
    print(json.dumps({k: r[k] for k in ("levels", "adjacent", "procurement")}, ensure_ascii=False))
