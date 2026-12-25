"""Check the common-price identity for industry estimates. Do not construct or splice a spot series."""

import argparse
from collections import Counter
from datetime import date
from decimal import Decimal as D
from fractions import Fraction
from pathlib import Path
from statistics import median

from . import emp_steel_cost_source as source
from .record import VERIFY, finish, fingerprints, months, private_directory, require

FILES = [*source.FILES, Path(__file__)]
OUT = VERIFY / source.DOC.name


def value_pair(day, series, mica, sc):
    """Cost and profit differences, not the implied revenue levels."""
    d, p = mica["cost"]-sc["cost"], mica["profit"]-sc["profit"]
    a, b = mica["cost_half"]+sc["cost_half"], mica["profit_half"]+sc["profit_half"]
    return dict(day=day, sample=series, cost_gap=d, profit_gap=p, cost_half=a, profit_half=b, gap=d+p,
                remainder=max(D(0), abs(d+p)-a-b), opposite=int(d*p < 0))


def slope(table, offset):
    """Eliminate b from l_i(a) <= b <= h_i(a). Arithmetic in exact rationals."""
    lower, upper = [], []
    for r in table:
        d, p, c, v = [Fraction(r[k]) for k in ("cost_gap", "profit_gap", "cost_half", "profit_half")]
        lower.append((d-c, p-v))
        upper.append((d+c, p+v))
    if offset:
        cuts = ((a-b, u-v) for a, u in lower for b, v in upper)
    else:
        cuts = iter(lower + [(-a, -u) for a, u in upper])
    lo, hi = Fraction(0), None
    for a, u in cuts:
        if u == 0:
            if a > 0:
                return False
        elif u > 0:
            hi = -a/u if hi is None else min(hi, -a/u)
        else:
            lo = max(lo, -a/u)
        if hi is not None and lo > hi:
            return False
    return True


def separate(sample, variable):
    """Relax to two distinct nonnegative profit multipliers and a free constant. Check feasibility only."""
    from scipy.optimize import linprog

    matrix, rhs = [], []
    for m, s in sample:
        for sign in (1, -1):
            # For positive direction take the lowest possible mica term and the highest SC term.
            def end(z, name):
                return float(z[name]*sign-z[name+"_half"])
            matrix.append([end(m, "profit"), -float(s["profit"]*sign+s["profit_half"]),
                           -float(s["cost"]*sign+s["cost_half"]), -sign])
            rhs.append(-end(m, "cost"))
    result = linprog([0.]*4, A_ub=matrix, b_ub=rhs, method="highs",
                     bounds=[(0, None), (0, None), (0, None) if variable else (1, 1), (None, None)])
    require(result.status in (0, 2), "Need a decisive feasibility check")
    return bool(result.success)


def score(sample, series):
    dates = sorted(sample)
    r = [value_pair(k, series, *sample[k]) for k in dates]
    def matches(a, b):
        return sum(abs(t["cost_gap"]*b+t["profit_gap"]*a) <= t["cost_half"]*b+t["profit_half"]*a for t in r)
    out = dict(n=len(r), start=dates[0], end=dates[-1], opposite=sum(v["opposite"] for v in r),
               exact=sum(abs(v["gap"]) <= D(".000001") for v in r), rounding=matches(1, 1),
               wide=sum(abs(v["gap"]) <= 2 for v in r), scale_113=matches(113, 100), inverse=matches(100, 113),
               positive=sum(v["gap"] > 0 for v in r), negative=sum(v["gap"] < 0 for v in r),
               strict_positive=sum(v["gap"] > 0 and v["remainder"] > 0 for v in r),
               strict_negative=sum(v["gap"] < 0 and v["remainder"] > 0 for v in r),
               median_abs_gap=float(median(abs(v["gap"]) for v in r)),
               median_remainder=float(median(v["remainder"] for v in r)), common_scale=slope(r, False),
               plus_constant=slope(r, True), separate=separate(sample.values(), False),
               flexible=separate(sample.values(), True))
    return out, r


def steel_sample(weekly, printed, bank):
    by_day = {route: {x["day"]: x for x in weekly if x["route"] == route} for route in ("sc", "mica")}
    require(sum(len(x) for x in by_day.values()) == len(weekly), "Duplicate date and route")
    dates = by_day["sc"].keys() & by_day["mica"].keys()
    require(dates == set(printed), "Exact same-day requirement")
    raw, simple = {}, {}
    for t in sorted(dates):
        m, s = by_day["mica"][t], by_day["sc"][t]
        r = printed[t]
        both = m["body"] and s["body"]
        require(r["证据"] == ("均为正文" if both else "摘要待核") and r["单位"] == "元/吨", "Pair tier")
        for label, obs in (("云母", m), ("辉石", s)):
            require(obs["source"] == r[label+"来源"] and D(r[label+"成本"]) == obs["cost"]
                    and D(r[label+"利润"]) == obs["profit"], "Cost fields")
        require(D(r["云母减辉石成本"]) == m["cost"]-s["cost"], "Signed process gap")
        raw[t] = (m, s)
        if both:
            simple[t] = (m, s)
    data, detail = {}, []
    for k, selected in (("body", simple), ("summary", {t: v for t, v in raw.items() if t not in simple}),
                        ("all", raw)):
        data[k], result = score(selected, k)
        if k != "all":
            detail.extend(result)
    for x in weekly:
        x["paired"] = int(x["day"] in dates)
        x["has_wind_b"] = int(x["day"] in bank)
    common = [x for x in weekly if x["has_wind_b"]]
    lags = Counter(x["lag"] for x in weekly)
    overview = dict(articles=len(weekly), unique_days=len(set(r["day"] for r in weekly)),
                    summaries=dict(Counter(x["ai_check"] for x in weekly)),
                    image_references=sum(x["image_refs"] for x in weekly),
                    losses=sum(x["profit"] < 0 for x in weekly), publication_lag={str(k): lags[k] for k in sorted(lags)},
                    dual_wind_b=len(dates & bank.keys()), single_wind_b=len(common),
                    single_wind_compatible=sum(abs(x["cost"]+x["profit"]-bank[x["day"]]) <=
                                               x["cost_half"]+x["profit_half"] for x in common))
    for route, obs in by_day.items():
        stamps = sorted(obs)
        delta = [(date.fromisoformat(b)-date.fromisoformat(a)).days for a, b in zip(stamps, stamps[1:])]
        overview[route] = dict(n=len(obs), start=stamps[0], end=stamps[-1], body=sum(x["body"] for x in obs.values()),
                               weekly=sum(k == 7 for k in delta), max_gap=max(delta))
    return data, sorted(detail, key=lambda z: z["day"]), overview


def previous(raw, prices):
    def obs(c, p):
        return dict(cost=c, profit=p, cost_half=D(".5"), profit_half=D(".5"))
    start, end = source.CONFIG["panels"]
    data, records = {}, []
    for name in ("archive", "panel"):
        keys = sorted(t for t in raw if name == "archive" or start <= t[:7] <= end)
        pairs = {t: (obs(raw[t][0], raw[t][2]), obs(raw[t][1], raw[t][3])) for t in keys if None not in raw[t]}
        v, detail = score(pairs, name)
        complete = pairs.keys() & prices.keys()
        v.update(dates=len(keys), cost_both=sum(None not in raw[t][:2] for t in keys),
                 margin_both=sum(None not in raw[t][2:] for t in keys), grades=len(complete))
        for i, route in enumerate(("mica", "sc")):
            for j, grade in enumerate(("battery", "industrial")):
                gap = [abs(raw[t][i]+raw[t][i+2]-prices[t][j]) for t in complete]
                v[route+"_"+grade] = dict(exact=sum(y <= D(".000001") for y in gap), within_two=sum(y <= 2 for y in gap))
        data[name] = v
        if name == "archive":
            records = detail
    return data, records


def run(steel, books, root, out):
    out = private_directory(out)
    weekly, printed, second = source.sample(steel)
    current, detail, meta = steel_sample(weekly, printed, source.wind(root))
    raw, prices = source.old(books, root)
    earlier, old_rows = previous(raw, prices)
    overlap = len(set(raw) & {x["day"] for x in weekly})
    require(overlap == 0, "Unexpected source overlap")
    cert = dict(sha256_lf=fingerprints(FILES), earlier=earlier, current=current, evidence=meta, second=second,
                day_overlap=overlap, missing_months=len(months(max(raw)[:7], meta["sc"]["start"][:7]))-2,
                reconstruction=False, appended_months=0)
    return finish(out, cert, {"quotes.csv": weekly, "differences.csv": detail, "old_differences.csv": old_rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("steel", "books", "root", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    result = run(**vars(args))
    print(result["evidence"]["articles"], result["current"]["all"]["n"], result["current"]["body"]["rounding"])
