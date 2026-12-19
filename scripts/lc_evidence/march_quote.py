"""Retrospective same-day diagnostic of March/April price bounds. Never changes the ledger."""
import argparse
import math
from itertools import product
from pathlib import Path

from . import joint_dates as jd
from . import march_quote_sources as src
from .record import (VERIFY, check_hashes, close, finish, fingerprints, mapped,
                     private_directory, read, require, rows)

PLAN = src.PLAN
OUT = VERIFY / "lc_evidence_march_quote_20261219.json"
FILES = [*jd.FILES, jd.OUT, *src.FILES, Path(__file__).resolve()]
METHODS = PLAN["futures"] + src.EXTRA
PRIMARY = jd.joint.PLAN["primary"]


def correction(p, f, a, b, offset=0):
    """Positive discrepancy violates the optimistic necessary condition. Keep the discount fixed."""
    require(all(math.isfinite(x) and x > 0 for x in [p, f, a, b, f+offset]), "Price or factor")
    cap = a*b*(f+offset)
    gap = p-cap
    drop = max(0., gap)
    increase = drop/(a*b)
    x = drop/(p+a*b*f)
    if offset == 0:
        close(1.e4*x, jd.market.cut(p, f, a, b))
    if drop > 0:
        close(p-drop, cap)
        close(p, a*b*(f+increase+offset))
        close(p*(1-x), a*b*(f*(1+x)+offset))
    return dict(cap=cap, gap=gap, spot_drop=drop, futures_add=increase,
                futures_ticks=math.ceil(increase/50 - 1.e-10), both_bp=1.e4*x)


def counterfactuals(day, quotes, pair):
    """Both dated legs, separately and as the optimistic envelope; no nearby substitutions."""
    groups = [[r] for r in pair] + [pair]
    for subset, m, a, b, (area, offset) in product(
            groups, METHODS, jd.joint.PLAN["survival"], jd.joint.PLAN["bond"], PLAN["adjustments"]):
        f = max(r[m] for r in subset)
        leg = "|".join(r["contract"] for r in subset if r[m] == f)
        for price in (["industrial_low"] if area == "substitute" else PLAN["spot"]):
            p = quotes[price]
            yield dict(day=day, group="pair" if len(subset) == 2 else leg, best=leg,
                       rule=m, price=price, delivery=area, offset=offset, a=a, b=b, p=p, f=f,
                       **correction(p, f, a, b, offset))


def primary(x):
    return all(x[k] == str(PRIMARY[k]) for k in ("production", "trade", "timing", "stock", "survival"))


def binding(folder, survey):
    parent = read(jd.OUT)
    jd.validate(parent)
    require(read(folder / "audit.json") == parent, "Verified prior ledger required")

    def table(name):
        return rows(folder / name, parent["local_sha256"][name])

    anchor = {(r["dates"], r["month"], r["method"]): r for r in table("quotes.csv")
              if r["depth"] == "1" and r["month"] in survey}
    required = [r for r in table("minimum.csv") if r["t"] in survey and primary(r)]
    require(len(required) == 4, "Primary material limits")
    for r in required:
        inv = survey[r["t"]]
        require(0 < float(r["minimum"]) <= float(r["cap"]) == inv["weekly"]
                <= inv["month_total"], "Material bound / timing")
    endpoints = {}
    for r in table("endpoints.csv"):
        if primary(r) and r["method"] == "benchmark" and float(r["bond"]) == PRIMARY["bond"]:
            triggers = set(r["trigger"].split("|"))
            require(r["free_ok"] == "True" and r["pivotal"] == "2024-03" and
                    set(survey) < triggers, "Joint trigger coverage")
            endpoints[r["dates"], r["intensity"]] = r
    require(len(endpoints) == 4, "Prior evidence")
    return anchor, endpoints, required


def focused(day, snapshots, data):
    selected = {(r["rule"], r["price"], r["delivery"]): r for r in data
                if r["group"] == "pair" and r["a"] == .99 and r["b"] == 1}
    mid = selected["benchmark", "midpoint", "standard"]
    gaps = {}
    for m in METHODS:
        for p in ["lower", "midpoint"]:
            gaps[m+"_"+p] = selected[m, p, "standard"]["gap"]
    for p in ["shown", "index", "fubao", "upper"]:
        gaps["benchmark_"+p] = selected["benchmark", p, "standard"]["gap"]
    return dict(day=day, gap_CNY_per_ton={k: round(v, 5) for k, v in gaps.items()},
                simultaneous_bp=round(mid["both_bp"], 8),
                futures_increase=round(mid["futures_add"], 6), ticks=mid["futures_ticks"],
                region_lower=round(selected["benchmark", "lower", "qinghai"]["gap"], 5),
                substitute_proxy=round(selected["benchmark", "industrial_low", "substitute"]["gap"], 5),
                last_bar=max(r["last_bar"] for r in snapshots),
                bar_hits=sum(r["bar_hits"] for r in snapshots),
                last_hit=max(r["last_until"] for r in snapshots),
                bid_hit=max(r["bid_until"] for r in snapshots))


def compute(base, ticks):
    require(PRIMARY["survival"] == .99 and PRIMARY["bond"] == 1, "Benchmark changed")
    home = base / "第一阶段_产业依据与方程检验/研究复核"
    f = home / "缺口补采_20261217/期货与报价"
    joint = base / "联合检验_20261219"
    raw = joint / "报价/原件"
    contracts = {c for s in PLAN["dates"] for c in s[3:5]}
    expiry = mapped([r for r in src.supplement(f, "expiry_crosscheck.csv")
                     if r["contract"] in contracts and r["date"] == r["report_day"]], "contract")
    quotes, bars, ends = src.public_archive(raw, f, expiry)
    ledger = jd.market.mat.ledger(home)
    inventory = src.inventory(raw, mapped(ledger, "month"))
    survey = {r["survey"][:7]: r for r in inventory}
    checked = joint / "库存倒算_兼容复验"
    if not checked.exists():
        checked = joint / "库存倒算"
    anchor, endpoints, required = binding(checked, survey)
    periods = jd.market.quotes(home, ledger)
    daily = {(r["trade_date"], r["contract"]): r for r in jd.market.carry.gfex(home, "market.csv")}
    tape = src.local_replay(ticks, f, quotes, bars, ends, daily)
    detail, checks = [], []
    for mode, day, target, c1, c2, _, _ in PLAN["dates"]:
        t = day[:7]
        x, q = periods[mode][t], quotes[day]
        require((day, target, c1, c2, survey[t]["survey"], "observed") ==
                tuple(x[k] for k in ["day", "target", "lo", "hi", "survey", "status"])
                and day < ends[c1] < target < ends[c2], "Date or expiry mismatch")
        close(q["midpoint"], x["P"])
        pair = [tape[day, c] for c in (c1, c2)]
        close(max(r["benchmark"] for r in pair), x["Fmax"])
        for k, m in [("benchmark", "benchmark"), ("day_high", "joint_high")]:
            prior = anchor[mode, t, m]
            require(prior["day"] == day, "Quote date moved")
            close(max(r[k] for r in pair)/q["midpoint"], float(prior["ratio"]))
        close(max(r["scheduled_bar"] for r in pair), max(r["scheduled_last"] for r in pair))
        cases = list(counterfactuals(day, q, pair))
        row = focused(day, pair, cases)
        if t == "2024-03":
            for intensity in ["low", "high"]:
                close(row["simultaneous_bp"], float(endpoints[mode, intensity]["release_bp"]))
        checks.append(dict(**row, article=q["article"], mode=mode))
        detail.extend(cases)
    report = dict(sources=len(read(src.CATALOG)["sources"]), expiries=ends, days=checks,
                  comparisons=len(detail), snapshots=sum(r["snapshots"] for r in tape.values()),
                  five_minute_rows=sum(r["bar_count"] for r in tape.values()),
                  bar_same_leg=sum(r["scheduled_bar"] == r["scheduled_last"] for r in tape.values()),
                  bar_same_envelope=len(checks),
                  matched_daily_fields=len(tape)*len(src.DAILY),
                  matched_lasts=sum(r["day_last"] == r["day_high"] for r in tape.values()),
                  weekly_match=len(survey), calendar_minus_weekly_t=[r["shift_tons"] for r in inventory],
                  other_triggers={d+"_"+i: len(set(v["trigger"].split("|"))-set(survey))
                                  for (d, i), v in endpoints.items()},
                  scheduled_exploratory=True, receipt_parity_identified=False, matched_trades=False,
                  direct_exchange_history=False, main_ledger_changed=False)
    return report, {"spot.csv": list(quotes.values()), "intraday.csv": list(tape.values()),
                    "requirements.csv": detail, "inventory.csv": inventory, "stock_floor.csv": required}


def validate(info):
    check_hashes(info, FILES)
    jd.validate(read(jd.OUT))
    z = info["summary"]
    require(info["scope"] == PLAN and z["sources"] == len(read(src.CATALOG)["sources"])
            and z["matched_daily_fields"] == 56 and z["weekly_match"] == 2
            and z["five_minute_rows"] == 360 and z["bar_same_envelope"] == 4
            and len(z["expiries"]) == 3 and z["snapshots"] > 0
            and z["comparisons"] == 4*3*len(METHODS)*4*(2*len(PLAN["spot"])+1)
            and min(z["other_triggers"].values()) > 0 and not z["main_ledger_changed"]
            and not z["direct_exchange_history"] and not z["receipt_parity_identified"]
            and not z["matched_trades"] and z["scheduled_exploratory"], "Coverage or interpretation")
    require([r["day"] for r in z["days"]] == [s[1] for s in PLAN["dates"]], "Day list")
    for r in z["days"]:
        g = r["gap_CNY_per_ton"]
        close(g["benchmark_lower"]+990, r["region_lower"])
        close(g["benchmark_midpoint"], (g["benchmark_lower"]+g["benchmark_upper"])/2)
        close(g["benchmark_midpoint"], .99*r["futures_increase"], 1.e-5)
        for p in ["lower", "midpoint"]:
            require(g["day_high_"+p] <= g["day_last_"+p] <= g["scheduled_last_"+p]
                    <= g["post_last_"+p] <= g["late_last_"+p], "Nested maxima")
        for m in METHODS:
            close(g[m+"_midpoint"]-g[m+"_lower"], g["benchmark_midpoint"]-g["benchmark_lower"])
    return z


def run(base, ticks, out):
    dst = private_directory(out)
    sig = fingerprints(FILES)
    m, tab = compute(base, ticks)
    info = dict(sha256_lf=sig, scope=PLAN, summary=m)
    validate(info)
    return finish(dst, info, tab)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["base", "ticks", "out"]:
        parser.add_argument("--"+key, type=Path)
    args = parser.parse_args()
    require(bool(args.base) == bool(args.ticks) == bool(args.out), "Supply all three paths")
    audit = run(args.base, args.ticks, args.out) if args.base else read(OUT)
    result = validate(audit)
    if args.base and OUT.exists():
        require(audit == read(OUT), "Mismatch with saved receipt")
    print("Historical quote check", result["matched_daily_fields"], result["comparisons"])
