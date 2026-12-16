"""Necessary carry inequality conditional on explicit inventory and price proxies."""

import argparse
import calendar
import json
from bisect import bisect_left
from collections import Counter
from datetime import date
from math import isfinite
from pathlib import Path

from . import underlying
from .record import (
    HERE,
    ROOT,
    VERIFY,
    audit,
    check_hashes,
    close,
    doc,
    fingerprints,
    finish,
    intake,
    mapped,
    measurement,
    private_directory,
    read,
    require,
    rows,
)

PLAN = underlying.PLAN
RATES = VERIFY / "official_auxiliary_replay_20261210.json"
FILES = [
    Path(__file__).resolve(),
    HERE / "carry_scope.json",
    HERE / "underlying.py",
    ROOT / "docs/06_equation_chain.md",
    doc("gfex_extra"),
    doc("measurement"),
    doc("intake"),
    RATES,
]
BAND = PLAN["additional_window"]


def prior(dates, t):
    i = bisect_left(dates, t) - 1
    require(i >= 0, "No strictly preceding proxy")
    return dates[i]


def days(a, b):
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


def diagnostic(p, f, q):
    require(all(isfinite(x) and x > 0 for x in (p, f, q)), "Positive prices and discount factor")
    diff = p - q * f
    eps = max(0, diff) / (p + q * f)
    if eps > 0:
        close(p * (1 - eps), q * f * (1 + eps))
    # This is a lower bound under nonnegative cost, physical loss and finance wedges.
    return {
        "basis": f - p,
        "minimum_signed_gap": diff,
        "signed_gap_bp": 10000 * diff / p,
        "minimum_quote_error_bp": 10000 * eps,
        "q_required": p / f,
    }


def gfex(home, name):
    return rows(home / "补采_期货/数据表" / name, read(doc("gfex_extra"))["local_sha256"][name])


def load(home, rates):
    bars = gfex(home, "market.csv")
    market = {(x["contract"], x["trade_date"]): x for x in bars}
    require(len(market) == len(bars), "Duplicate futures bar")
    spot = mapped(measurement(home, "daily_local.csv", "计算结果"), "date")
    stock = mapped(intake(home, "lc_inventory.csv"), "date")
    warehouse = mapped(gfex(home, "warrants.csv"), "date")
    [source] = [
        x
        for x in read(RATES)["normalized_files"]
        if x["path"].endswith("/chinabond_mof_govt_yield_daily.csv")
    ]
    bond = mapped(
        [x for x in rows(rates, source["sha256"]) if x["tenor"] == "3M" and x["date"] <= PLAN["last"]],
        "date",
    )
    pairs = gfex(home, "paired_prices.csv")
    old = {(o["code"], o["t"], o["method"]): o for o in measurement(home, "tenor_stock.csv", "计算结果")}
    require(len(old) == len(pairs), "Original pair accounting")
    for x in pairs:
        key = x["contract"], x["date"]
        first = old.pop((*key, x["method"]))
        require(x["expiry_rule_proxy"] == market[key]["expiry_rule_proxy"] == first["end"], "Expiry")
        close(float(x["close"]), float(first["F"]))
        close(float(x["spot"]), float(first["P"]))
        close(float(x["spot"]), float(spot[key[1]]["P"]))
        for k, j in (("close", "close_price"), ("settle", "settlement_price")):
            close(float(x[k]), float(market[key][j]))
    return market, pairs, spot, stock, warehouse, bond


def sample(k, bar, spot, stock, warehouse, bond, method):
    code, t = k
    e = bar["expiry_rule_proxy"]
    h = days(t, e)
    require(h == int(bar["calendar_days_left"]) and 0 < h and t <= PLAN["last"], "Tenor")
    i, w, y = [prior(sorted(tape), t) for tape in (stock, warehouse, bond)]
    require(bond[y]["unit"] == "percent_per_annum", "Units")
    ann = float(bond[y]["yield_pct_pa"])
    q = (1 + ann / 100) ** (-h / 365)
    p = float(spot[t]["P"])
    settle = bar["settlement_price"]
    r = {
        "contract": code,
        "date": t,
        "method": method,
        "end_proxy": e,
        "days": h,
        "in_sample_expiry": e <= PLAN["last"],
        "in_band": BAND[0] <= h <= BAND[1],
        "spot": p,
        "flag": bar["settlement_flag"],
        "volume": int(bar["volume"]),
        "prior_survey": i,
        "smelter_t": float(stock[i]["smelter_t"]),
        "prior_warrants": w,
        "warrants": int(warehouse[w]["total"]),
        "prior_bond": y,
        "annual_pct": ann,
        "discount_proxy": q,
        "stock_lag": days(i, t),
        "rate_lag": days(y, t),
    }
    for field, raw in [("close", bar["close_price"]), ("settle", settle)]:
        r[field] = float(raw) if raw else None
        for prefix, discount in [("unit", 1), ("prior", q)]:
            metrics = diagnostic(p, float(raw), discount) if raw else dict.fromkeys(diagnostic(1, 1, 1))
            for tag, v in metrics.items():
                r[field + "_" + prefix + "_" + tag] = v
    return r


def detail(panel, discount):
    def failures(r, k, e):
        return r[k + "_" + discount + "_minimum_quote_error_bp"] > e + 1e-9

    common = [v for v in panel if v["settle"] is not None and v["smelter_t"] > 0]

    def both(e):
        return [r for r in common if failures(r, "close", e) and failures(r, "settle", e)]

    critical = both(0)
    return {
        "n_comparable": len(common),
        "close_only_test": sum(failures(r, "close", 0) for r in common),
        "settle_only_test": sum(failures(r, "settle", 0) for r in common),
        "incompatible_under_both": {str(e): len(both(e)) for e in PLAN["price_error_bps"]},
        "distinct_contracts_with_any_incompatibility": len({v["contract"] for v in critical}),
        "with_positive_prior_receipts": sum(v["warrants"] > 0 for v in critical),
        "with_prior_survey_at_most_week_old": sum(v["stock_lag"] <= 7 for v in critical),
        "sign_disagreement": sum(failures(r, "close", 0) != failures(r, "settle", 0) for r in common),
        "one_month_contracts_all_dates_incompatible": sum(
            all(r in critical for r in common if r["contract"] == c)
            for c in {r["contract"] for r in common}
        ),
    }


def summarize(panel):
    require(panel, "Empty comparison")
    return {
        "n": len(panel),
        "dates": len({r["date"] for r in panel}),
        "contracts": len({r["contract"] for r in panel}),
        "positive_prior_smelter": sum(r["smelter_t"] > 0 for r in panel),
        "positive_prior_receipts": sum(r["warrants"] > 0 for r in panel),
        "max_stock_age_days": max(r["stock_lag"] for r in panel),
        "max_yield_age_days": max(r["rate_lag"] for r in panel),
        "discounts": {k: detail(panel, k) for k in ("unit", "prior")},
    }


def floor_bound(observations, threshold):
    # In ratios of inventory to chosen exposure, all rows impose upper bounds on the floor,
    # but only rows incompatible with positive storage also impose lower bounds.
    require(all(x > 0 and isfinite(x) for x, _ in observations), "Positive exposure")
    constrained = [x for x, bp in observations if bp > threshold + 1e-9]
    if not constrained:
        return 0, 0.0
    high, low = max(constrained), min(x for x, _ in observations)
    bound = max(0.0, (high - low) / (high + low))
    require((1 - bound) * high <= (1 + bound) * low + 1e-8, "Infeasible computed bound")
    return len(constrained), bound


def floor_exercise(clean, stock, monthly):
    dates = []
    for r in clean:
        t = r["date"]
        if t not in stock:
            continue
        m = t[:7]
        y, j = map(int, m.split("-"))
        prior_m = f"{y - int(j == 1):04}-{(j - 2) % 12 + 1:02}"

        def daily(k):
            return float(monthly[k]["lc_output_t"]) / calendar.monthrange(*map(int, k.split("-")))[1]

        s = float(stock[t]["smelter_t"])
        budget = min(r[k + "_unit_minimum_quote_error_bp"] for k in ("close", "settle"))
        dates.append(
            {
                "date": t,
                "contract": r["contract"],
                "tonnes": s,
                "days_current_output": s / daily(m),
                "days_previous_output": s / daily(prior_m),
                "common_price_budget_bp": budget,
            }
        )
    require(len(dates) == len({v["date"] for v in dates}) > 1, "Distinct contemporaneous days")
    stats = {}
    for k in ("tonnes", "days_current_output", "days_previous_output"):
        values = [(r[k], r["common_price_budget_bp"]) for r in dates]
        stats[k] = {}
        for threshold in PLAN["price_error_bps"]:
            n, b = floor_bound(values, threshold)
            deletion = min(
                floor_bound(values[:i] + values[i + 1 :], threshold)[1] for i in range(len(values))
            )
            stats[k][str(threshold)] = {
                "forced_zero": n,
                "min_relative_error": round(b, 6),
                "lower_bound_after_any_one_deletion": round(deletion, 6),
            }
    return dates, {
        "same_date_rows": len(dates),
        "contract_count": len({r["contract"] for r in dates}),
        "bounds": stats,
    }


def compute(home, rates, options, out):
    directory = private_directory(out)
    market, pairs, spot, stock, warehouse, bond = load(home, rates)
    pair_keys = {(v["contract"], v["date"]) for v in pairs}
    checks, option_stats = underlying.check(options, market, pair_keys)
    fixed = []
    for p in pairs:
        k = p["contract"], p["date"]
        fixed.append(sample(k, market[k], spot, stock, warehouse, bond, p["method"]))
    require(all(a["flag"] == "in_range" for a in fixed), "Revisit fixed sample flags")
    de_duped = list({(p["contract"], p["date"]): dict(p, method="distinct") for p in fixed}.values())
    window = [
        sample(k, b, spot, stock, warehouse, bond, "band")
        for k, b in sorted(market.items())
        if BAND[0] <= int(b["calendar_days_left"]) <= BAND[1]
    ]
    gaps = gfex(home, "missing_bars.csv")
    unavailable = [v for v in gaps if BAND[0] <= int(v["calendar_days_left"]) <= BAND[1]]
    clean = [r for r in window if r["flag"] == "in_range"]
    fixed_methods = {s: summarize([r for r in fixed if r["method"] == s]) for s in ("10th", "30d")}
    signed_flips = sum((r["close"] - r["spot"]) * (r["settle"] - r["spot"]) < 0 for r in fixed)
    contemporaneous, floor = floor_exercise(
        clean, stock, mapped(intake(home, "monthly_context.csv"), "month")
    )
    report = {
        "sha256_lf": fingerprints(FILES),
        "fixed_floor_sensitivity": floor,
        "options": option_stats,
        "last": PLAN["last"],
        "fixed_missing": "LC2403 30d, original start or spot missing, not replaced",
        "fixed_methods": fixed_methods,
        "fixed_rows": summarize(fixed),
        "distinct_fixed": summarize(de_duped),
        "fixed_strict_basis_flips": signed_flips,
        "band_overlapping_original": len({(r["contract"], r["date"]) for r in window} & pair_keys),
        "band_missing_bars": len(unavailable),
        "band_flags": dict(Counter(r["flag"] for r in window)),
        "band_available": summarize(window),
        "band_clean": summarize(clean),
        "clean_in_sample_expiry": summarize([r for r in clean if r["in_sample_expiry"]]),
        "sensitivity_to_cleaning": {
            "missing_close_only_count": sum(r["settle"] is None for r in window),
            "all_close_below_spot": sum(r["close"] < r["spot"] for r in window),
            "clean_close_below_spot": sum(r["close"] < r["spot"] for r in clean),
        },
        "interpretation": "A failure is conditional on privately owned positive discretionary I and a like-for-like payoff. Passing the lower bound does not verify the model. Cannot use total stocks or warrants as direct I, identify convenience yield or interpret F-P as a premium.",
        "official_exchange_history_verified": False,
        "model_rejected": False,
        "structural_parameters_estimated": False,
        "local_replay": "python -m scripts.lc_evidence.carry --home HOME --rates DAILY_3M_CSV --options CMO_CSV --out NEW",
    }
    return finish(
        directory,
        report,
        {
            "标的逐合约核验.csv": checks,
            "固定日配对.csv": fixed,
            "全部期限窗口.csv": window,
            "同日库存与周转量.csv": contemporaneous,
        },
    )


def verify():
    r = read(audit("carry"))
    check_hashes(r, FILES)
    require(sum(r["band_flags"].values()) == r["band_available"]["n"], "Missing disclosure")
    require(r["band_clean"]["n"] == r["band_flags"]["in_range"], "Flag leakage")
    for label in ["fixed_rows", "distinct_fixed", "band_available", "band_clean", "clean_in_sample_expiry"]:
        x = r[label]
        for item in x["discounts"].values():
            bounds = list(item["incompatible_under_both"].values())
            require(
                bounds == sorted(bounds, reverse=True)
                and bounds[0] <= min(item["close_only_test"], item["settle_only_test"]),
                "Bounds",
            )
            require(item["n_comparable"] <= x["positive_prior_smelter"] <= x["n"], "Sample boundary")
    return r


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["home", "rates", "options", "out"]:
        parser.add_argument("--" + name, type=Path)
    args = vars(parser.parse_args())
    require(not any(args.values()) or all(args.values()), "Specify all four paths or none")
    audit_row = verify() if not args["home"] else compute(**args)
    print(
        json.dumps(
            {
                k: v["discounts"]["unit"]["incompatible_under_both"]
                for k, v in audit_row.items()
                if isinstance(v, dict) and "discounts" in v
            }
        )
    )
