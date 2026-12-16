"""Retrospective material-cost sensitivity on the existing, unfilled monthly endpoints."""

import argparse
import csv
import json
import math
from itertools import pairwise
from pathlib import Path

import mofcom_inputs as weekly
from mofcom_inputs import ROOT, digest, ensure, read, write_json, write_rows

HERE = Path(__file__).resolve().parent
DESIGN = HERE / "ash_comparison.json"
PLAN = read(DESIGN)
STAGE = ROOT / "docs/validation"
MARKET = STAGE / "lc_phase1_measurement_20261216.json"
SOURCE = ROOT / "references/lc_phase1_sources_20261216.csv"
DATES = STAGE / "lc_phase1_endpoint_dates_20261216.csv"
NBS = STAGE / "lc_phase1_spring_quotes_20261216.csv"
SPRING = STAGE / "lc_phase1_spring_20261216.json"
ENDPOINT = STAGE / "lc_phase1_endpoint_audit_20261216.json"
META = STAGE / "lc_phase1_ash_comparison_20261216.json"
SCHEMES = tuple(PLAN["comparisons"])
Q = PLAN["per_tonne"]
TOL = PLAN["threshold"]


def load_csv(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check_close(x, y):
    ensure(math.isclose(x, y, abs_tol=TOL, rel_tol=TOL), "accounting identity")


def sign(x):
    return int(x > TOL) - int(x < -TOL)


def check_nbs(observations):
    ensure(digest(NBS, True) == read(SPRING)["sha256_lf"][NBS.relative_to(ROOT).as_posix()], "NBS release")
    prices = load_csv(NBS)
    ensure(len(prices) == len({(r["ref"], r["item"]) for r in prices}) == 204, "original dekads")
    for row in observations:
        for k, material in [("acid", "浓硫酸"), ("naoh", "烧碱")]:
            values = [
                float(x["price_cny_t"])
                for x in prices
                if x["ref"].split("_")[1] == row["month"] and x["item"] == k
            ]
            ensure(len(values) == int(row["n_dekads"]), "inconsistent coverage")
            if len(values) == 3:
                check_close(float(row[k]), math.fsum(values) / 3 * Q[material])
            else:
                ensure(len(values) == 2 and not row[k] and not row["basket"], "missing month retained")


def inputs(home):
    weekly.verify()
    series, different = weekly.inspect(home / "商务部周度化工核验" / "原件")
    ensure(not different, "MOFCOM release changed")
    _, prices = weekly.aggregate(series)
    local = home / "经营成本核对"
    for f in ["安居投入.csv", "联合观察月表.csv"]:
        ensure(
            digest(local / f) == read(MARKET)["local_output_sha256"][local.name][f], "licensed input digest"
        )
    [eia] = [r for r in load_csv(SOURCE) if r["key"] == PLAN["eia"]["key"]]
    ensure(digest(home / "来源原件" / "TQ_EIA.pdf") == eia["sha256"], "engineering source")
    basis = {v["item"]: v for v in load_csv(local / "安居投入.csv")}
    for k, n in Q.items():
        r = basis[k]
        check_close(n, float(r["annual_qty"]) / float(r["annual_product_t"]))
        ensure(n == float(r["qty_per_t"]) and r["source"] == eia["key"], "input specification")
    observations = load_csv(local / "联合观察月表.csv")
    ensure(
        digest(DATES, True) == read(ENDPOINT)["sha256_lf"][DATES.relative_to(ROOT).as_posix()],
        "endpoint dates",
    )
    ensure([r["month"] for r in prices] == [r["month"] for r in observations], "misaligned panel")
    check_nbs(observations)
    return observations, prices


def levels(row, prices):
    raw = {k: float(prices[k]) for k in ["ash_mean", "ash_last", "acid_mean"]}
    soda = Q["纯碱"] * raw["ash_mean"]
    result = {
        "month": row["month"],
        "cpi": float(row["cpi"]),
        "ash": raw["ash_mean"],
        "ash_amount": soda,
        "last_amount": Q["纯碱"] * raw["ash_last"],
        "acid_quote_alt": raw["acid_mean"],
        **dict.fromkeys(SCHEMES),
    }
    ensure(result["cpi"] > 0 and min(raw.values()) > 0, "nonpositive level")
    if not row["basket"]:
        ensure(not row["naoh"] and not row["acid"], "inconsistent baseline gap")
        return result
    base = float(row["basket"])
    dry = Q["矿石干重"] * float(row["sc6_cny"])
    # The prior monthly ledger already converts the two NBS quotes into amounts per tonne LC.
    acid = float(row["acid"])
    caustic = float(row["naoh"])
    check_close(base, dry + acid + caustic)
    result.update(
        original=base,
        mean_ash=base + soda,
        last_ash=base + result["last_amount"],
        mean_swap=dry + caustic + soda + Q["浓硫酸"] * raw["acid_mean"],
    )
    return result


def energy(gap):
    # Price gaps in terminal yuan: conversion does not require an energy price level.
    power = -gap / Q["电"]
    gas = -gap / Q["天然气"]
    check_close(gap + power * Q["电"], 0)
    check_close(gap + gas * Q["天然气"], 0)
    steps = PLAN["energy_unit_steps"]
    both = Q["电"] * steps["electricity_cny_kwh"] + Q["天然气"] * steps["gas_cny_m3"]
    return {"power_offset": power, "gas_offset": gas, "larger_than_both_steps": int(abs(gap) > both + TOL)}


def changes(a, b, periods):
    growth = {k: math.log((b[k] / b["cpi"]) / (a[k] / a["cpi"])) for k in SCHEMES}
    difference = growth["mean_ash"] - growth["original"]
    check_close(
        difference, math.log1p(b["ash_amount"] / b["original"]) - math.log1p(a["ash_amount"] / a["original"])
    )
    ratio = b["cpi"] / a["cpi"]
    gap = b["mean_ash"] - a["mean_ash"] * ratio
    price_effect = b["ash_amount"] - a["ash_amount"] * ratio
    check_close(gap, b["original"] - a["original"] * ratio + price_effect)
    ensure(sign(gap) == sign(growth["mean_ash"]), "nominal to real conversion")
    return {
        "start": a["month"],
        "end": b["month"],
        "months": periods,
        **growth,
        "delta_log_effect": difference,
        "original_pct": 100 * math.expm1(growth["original"]),
        "ash_pct": 100 * math.expm1(growth["mean_ash"]),
        "rate_gap_pp": 100 * (math.expm1(growth["mean_ash"]) - math.expm1(growth["original"])),
        "ash_amount_change": price_effect,
        "total_change": gap,
        "ash_flip": int(sign(growth["mean_ash"]) * sign(growth["original"]) < 0),
        "last_flip": int(sign(growth["last_ash"]) * sign(growth["mean_ash"]) < 0),
        "acid_flip": int(sign(growth["mean_swap"]) * sign(growth["mean_ash"]) < 0),
        **energy(gap),
    }


def provenance():
    return {
        x.relative_to(ROOT).as_posix(): digest(x, True)
        for x in [
            Path(__file__).resolve(),
            DESIGN,
            weekly.REG,
            weekly.META,
            HERE / "mofcom_inputs.py",
            MARKET,
            SOURCE,
            ENDPOINT,
            DATES,
            NBS,
            SPRING,
        ]
    }


def contrasts(items, observations):
    keep = [x for x in items if x["original"] is not None]
    by_month = {v["month"]: v for v in observations}
    diffs = []
    for (a, b), r in zip(pairwise(keep), load_csv(DATES), strict=True):
        ensure(a["month"] == r["start"] and b["month"] == r["end"], "incorrect interval boundaries")
        row = changes(a, b, int(r["months"]))
        old = by_month[b["month"]]["dlog_basket"]
        if row["months"] == 1:
            check_close(float(old), row["original"])
        else:
            ensure(row["months"] == 2 and not old, "inserted gap month")
        diffs.append(row)
    for k in SCHEMES:
        check_close(
            math.fsum(r[k] for r in diffs),
            math.log((keep[-1][k] / keep[-1]["cpi"]) / (keep[0][k] / keep[0]["cpi"])),
        )
    return diffs


def summarize(diffs):
    return {
        "number": len(diffs),
        **{
            k: sum(r[k] for r in diffs)
            for k in ("ash_flip", "last_flip", "acid_flip", "larger_than_both_steps")
        },
        "ash_raises_log_change": sum(sign(r["delta_log_effect"]) > 0 for r in diffs),
        "ash_lowers_log_change": sum(sign(r["delta_log_effect"]) < 0 for r in diffs),
    }


def dump(file, data, labels):
    lines = []
    for values in data:
        ensure(len(values) == len(labels), "local columns")
        lines.append(
            {
                key: (format(x, ".15g") if isinstance(x, float) else x)
                for key, x in zip(labels, values.values(), strict=True)
            }
        )
    write_rows(file, lines)


def replay(home, out):
    observations, prices = inputs(home)
    items = [levels(row, price) for row, price in zip(observations, prices, strict=True)]
    diffs = contrasts(items, observations)
    out.mkdir(parents=True, exist_ok=False)
    dump(
        out / "四项投入月表_仅本地.csv",
        items,
        [
            "所属月",
            "原平减指数",
            "纯碱周价月均_元每吨",
            "纯碱月均用量折价_元每吨LC",
            "纯碱末周用量折价_元每吨LC",
            "商务部硫酸周价月均_元每吨",
            "原三项_元每吨LC",
            "加纯碱月均_元每吨LC",
            "加纯碱末周_元每吨LC",
            "加纯碱月均并换硫酸来源_元每吨LC",
        ],
    )
    dump(
        out / "同端点变化与能源抵消幅度_仅本地.csv",
        diffs,
        [
            "起始月",
            "终止月",
            "累计月数",
            "原三项_实际对数变化",
            "加纯碱月均_实际对数变化",
            "改用末周_实际对数变化",
            "另换硫酸来源_实际对数变化",
            "加纯碱带来的对数变化差",
            "三项实际累计涨跌幅_百分数",
            "四项实际累计涨跌幅_百分数",
            "四项减三项涨跌幅_百分点",
            "纯碱折价变化_终月元每吨LC",
            "四项合计变化_终月元每吨LC",
            "加纯碱方向翻转",
            "改用末周方向翻转",
            "另换硫酸方向翻转",
            "单靠电价抵消所需实际变化_终月元每千瓦时",
            "单靠气价抵消所需实际变化_终月元每立方米",
            "四项变化绝对值大于电1分和气1角合计影响",
        ],
    )
    info = {
        "sha256_lf": provenance(),
        "months": len(items),
        "levels": sum(r["original"] is not None for r in items),
        "single": summarize([r for r in diffs if r["months"] == 1]),
        "cumulative": summarize([r for r in diffs if r["months"] == 2]),
        "annual_design_only": True,
        "timing_verified": False,
        "plant_cost_verified": False,
        "monthly_values_inserted": 0,
        "historical_panel_overwritten": False,
        "real_parameters_estimated": False,
        "licensed_values_in_public_release": False,
        "command": "python scripts/lc_phase1/ash_comparison.py --home <evidence-folder> --out local/ash_sensitivity",
        "local_sha256": {f.name: digest(f) for f in sorted(out.glob("*.csv"))},
    }
    write_json(out / "四项投入对照核验.json", info)
    return info


def verify():
    weekly.verify()
    r = read(META)
    ensure(provenance() == r["sha256_lf"], "source fingerprints")
    ensure(
        (r["months"], r["levels"], r["single"]["number"], r["cumulative"]["number"]) == (35, 32, 28, 3),
        "strict sample",
    )
    for group in (r["single"], r["cumulative"]):
        ensure(all(0 <= v <= group["number"] for v in group.values()), "invalid counts")
        ensure(
            group["ash_raises_log_change"] + group["ash_lowers_log_change"] <= group["number"],
            "change accounting",
        )
    ensure(
        not any(
            r[k]
            for k in [
                "timing_verified",
                "plant_cost_verified",
                "monthly_values_inserted",
                "historical_panel_overwritten",
                "real_parameters_estimated",
                "licensed_values_in_public_release",
            ]
        ),
        "scope",
    )
    return r


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = verify()
    ensure(bool(args.home) == bool(args.out), "supply --home and --out together")
    if args.home:
        ensure(replay(args.home, args.out) == report, "local values or counts changed")
    print(
        json.dumps(
            {
                "monthly": report["single"],
                "two_month": report["cumulative"],
                "private_replayed": bool(args.home),
            }
        )
    )
