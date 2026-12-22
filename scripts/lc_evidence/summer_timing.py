"""Section 141. Four new monthly changes, public information and delivery dates."""
import argparse
from math import log, sqrt
from pathlib import Path

import numpy as np

from . import month_sensitivity as ms, summer_timing_sources as src
from .record import (VERIFY, check_hashes, close, doc, finish, fingerprints, mapped, measurement,
                     months, private_directory, read, require, rows, write_json)

OUT = VERIFY/"lc_evidence_summer_timing_20261223.json"
SPEC = VERIFY/"lc_evidence_summer_timing_scope_20261223.json"
FILES = list(dict.fromkeys([*ms.FILES, ms.OUT, src.SOURCES, SPEC,
                            Path(src.__file__).resolve(), Path(__file__).resolve()]))
DATES = months("2024-05", "2025-09")
TAIL = DATES[12:16]
SERIES = ["p", "nominal", "q", "r"]
STEPS = ["2025-07-14", "2025-07-17", "2025-07-22", "2025-07-25", "2025-07-31",
         "2025-08-01", "2025-08-08", "2025-08-11", "2025-08-14"]


def ss(x):
    return float(np.sum((x-np.mean(x))**2))


def increase(old, x):
    n = len(old)
    return float(n/(n+1)*(x-np.mean(old))**2)


def sequential(x):
    """The four increments telescope. Never center the early updates on later months."""
    require(x.shape == (15,) and np.isfinite(x).all() and ss(x) > 0., "Series")
    increments = []
    for j in range(11, 15):
        h = increase(x[:j], x[j])
        close(h, ss(x[:j+1])-ss(x[:j]), 1.e-12)
        increments.append(h/ss(x))
    close(sum(increments), 1-ss(x[:11])/ss(x), 1.e-12)
    return increments


def comparison(prior, lower):
    """Ex post diagnostic for the final price observation only. Hold the first 14
    actual changes fixed. Compute the admissible range for the *last* change.
    """
    require(prior.shape == (14,) and lower > 0., "Tail reference")
    budget = 14*prior[:11].var(ddof=1)/lower**2-ss(prior)
    if budget < 0.:
        return None
    radius = sqrt(15/14*budget)
    return [float(np.mean(prior)-radius), float(np.mean(prior)+radius)]


def quote(market, day, code):
    row = market.get((day, code))
    if row is None:
        return dict(price=None, volume=None, anomaly="missing")
    v = int(row["volume"])
    if v == 0:
        return dict(price=None, volume=0, anomaly="no_trade")
    price = int(row["close_price"])
    require(v > 0 and 0 < int(row["low_price"]) <= price <= int(row["high_price"]), "Close range")
    flag = "one_price" if row["low_price"] == row["high_price"] else ""
    if row["settlement_flag"] != "in_range":
        flag += ("+" if flag else "")+row["settlement_flag"]
    return dict(price=price, volume=v, anomaly=flag)


def source(base):
    path = base/"第一阶段_产业依据与方程检验/研究复核"
    meta = read(doc("gfex_extra"))["local_sha256"]

    def table(file):
        return rows(path/"补采_期货/数据表"/file, meta[file])

    spot = mapped(measurement(path, "daily_local.csv", "计算结果"), "date")
    warrants = mapped(table("warrants.csv"), "date")
    raw = table("market.csv")
    market = {(z["trade_date"], z["contract"]): z for z in raw}
    require(len(market) == len(raw), "Duplicate contract-day")
    days = sorted({t for t, _ in market})
    sessions = {m: [d for d in days if d[:7] == m] for m in DATES}
    endpoints = [sessions[m][9] for m in DATES]
    panel = mapped(ms.br.tp.tc.costs.panel(base), "month")
    cpi = ms.br.tp.tc.ec.rates.cpi()
    physical = ms.observed(base)
    prices = np.array([log(float(spot[t]["P"])) for t in endpoints])
    cpis = np.log([cpi[m][0] for m in DATES])
    series = dict(p=physical["p"][:, -1], nominal=np.diff(prices[:-1]), q=physical["q"], r=physical["r"])
    close(max(abs(series["p"]-np.diff((prices-cpis)[:-1]))), 0., 1.e-11)
    for i, m in enumerate(DATES):
        if i < 16:
            require(endpoints[i] == panel[m]["quote_date"], "Quote calendar")
        if i >= 11:
            require(panel[m]["report"] == "TH2603" and panel[m]["report_date"] == "2026-03-12",
                    "Physical vintage")
            require(panel[m]["cpi_date"][:7] > m and panel[m]["published_at"][:7] > m,
                    "Check contemporaneous availability")
    require((endpoints[13], endpoints[14], endpoints[15], endpoints[16]) ==
            ("2025-06-16", STEPS[0], STEPS[-1], "2025-09-12"), "Summer timing")
    return spot, warrants, market, days, sessions, panel, endpoints, series, np.diff(cpis)


def code(month):
    return "LC"+month[2:].replace("-", "")


def log_change(a, b):
    require(a > 0. and b > 0., "Observable price")
    return log(b/a)


def trace(inputs, events):
    spot, warrants, market, days, _, panel, endpoints, series, cpi = inputs
    detail, blocks = [], {}
    for j in range(12, 17):
        m, previous, end = DATES[j], endpoints[j-1], endpoints[j]
        subset = [d for d in days if previous <= d <= end]
        fixed = "LC2510" if j == 16 else code(DATES[j+1])
        opening = float(spot[previous]["P"])
        v = []
        for t in subset:
            current = float(spot[t]["P"])
            a = quote(market, t, fixed)
            b = quote(market, t, "LC2509")
            exp = quote(market, t, code(m))
            require(a["price"] and b["price"], "Unobserved next or September contract")
            require(market[t, fixed]["expiry_rule_proxy"][:7] > m and
                    market[t, "LC2509"]["expiry_rule_proxy"] == endpoints[-1], "Delivery month")
            if not exp["anomaly"] == "missing":
                require(market[t, code(m)]["expiry_rule_proxy"] == end, "Expiring month")
            x = log_change(opening, current)
            known = [name for name, z in events.items() if z["first_full"] and z["first_full"] <= t]
            v.append(dict(month=m, day=t, fixed=fixed, spot=current, warrants_close=int(warrants[t]["total"]),
                          nominal=x, unfinished_score=increase(series["nominal"][:j-1], x),
                          fixed_close=a["price"], fixed_volume=a["volume"], fixed_flag=a["anomaly"],
                          sep_close=b["price"], sep_volume=b["volume"], sep_flag=b["anomaly"],
                          near_close=exp["price"], near_volume=exp["volume"], near_flag=exp["anomaly"],
                          earliest_full_session_passed="|".join(known),
                          current_cpi_public=panel[m]["cpi_date"] < t,
                          current_production_published=panel[m]["published_at"][:10] < t))
        require(not any(z["current_cpi_public"] or z["current_production_published"] for z in v),
                "Endpoint information")
        detail.extend(v)
        if j <= 15:
            close(v[-1]["nominal"]-cpi[j-1], series["p"][j-1], 1.e-11)
        blocks[m] = dict(start=previous, end=end, sessions=len(v), target=fixed,
                         change_next=log_change(v[0]["fixed_close"], v[-1]["fixed_close"]),
                         change_september=log_change(v[0]["sep_close"], v[-1]["sep_close"]),
                         change_spot=v[-1]["nominal"], change_real=v[-1]["nominal"]-cpi[j-1],
                         near_absent=sum(not z["near_close"] for z in v),
                         next_flagged=sum(bool(z["fixed_flag"]) for z in v),
                         near_flagged=sum(bool(z["near_flag"]) and bool(z["near_close"]) for z in v),
                         cpi_date=panel[m]["cpi_date"], survey_stamp=panel[m]["published_at"])
    return detail, blocks


def august(detail, series, cpi, lower):
    """Within-period accounting uses nominal quotes and the first 14 nominal changes.
    The CPI adjustment and normalization by the 15-month total are retrospective.
    """
    rows = {z["day"]: z for z in detail if z["month"] == "2025-08"}
    require(len(rows) == 24 and all(k in rows for k in STEPS) and
            "outside_range" in rows["2025-08-11"]["fixed_flag"], "August coverage")
    p = series["p"]
    total = ss(p)
    first = rows[STEPS[0]]
    start = first["unfinished_score"]/total
    marks = {}
    for t in STEPS:
        z = rows[t]
        marks[t] = dict(spot=z["nominal"],
                        september=log_change(first["sep_close"], z["sep_close"]),
                        score=z["unfinished_score"]/total)
    correction = (increase(p[:14], p[-1])-rows[STEPS[-1]]["unfinished_score"])/total
    before = rows["2025-08-08"]["unfinished_score"]/total
    first_post = rows["2025-08-11"]["unfinished_score"]/total
    last = rows[STEPS[-1]]["unfinished_score"]/total
    ledger = [start, before-start, first_post-before, last-first_post, correction]
    bound = {}
    for k in ["p", "nominal"]:
        # Compare accumulated spot moves to a fixed target size only. No new policy
        # moment or interim observation is put into the original monthly sample.
        prior = series[k][:14]
        region = comparison(prior, lower)
        require(region is not None and region[0] < 0. < region[1], "Price-only interval")
        above = [t for t, z in rows.items() if z["nominal"] > region[1]]
        references = {}
        for t in ("2025-07-25", "2025-08-08", "2025-08-11", "2025-08-14"):
            z = rows[t]
            references[t] = float(prior[:11].std(ddof=1)/np.r_[prior, z["nominal"]].std(ddof=1))
        bound[k] = dict(interval=region, above=above, end_ratios=references)
    close(cpi[14], 0., 1.e-12)
    close(sum(ledger), sequential(p)[-1], 1.e-12)
    return dict(ledger=ledger, marks=marks, price_only=bound)


def independent(data, impacts, aug, detail, deliveries, blocks, clocks):
    """Use the signed monthly table rather than day offsets, and the variance
    identity in pair differences rather than the recursive formula.
    """
    _, _, market, days, _, panel, _, _, _ = data
    previous = None
    series = {k: [] for k in SERIES}
    for month in DATES[:16]:
        z = panel[month]
        price = float(z["spot"])
        vector = [price/float(z["cpi"]), price,
                  sum(float(z[k+"_t"]) for k in ["sc", "mica", "salt"]),
                  float(z["mica_t"])/float(z["sc_t"])]
        if previous is not None:
            for name, new, old in zip(SERIES, vector, previous):
                series[name].append(log(new/old))
        previous = vector

    def dispersion(x):
        return sum((a-b)**2 for j, a in enumerate(x) for b in x[:j])/len(x)

    for k, x in series.items():
        for i in range(11, 15):
            increase_ss = dispersion(x[:i+1])-dispersion(x[:i])
            close(increase_ss/dispersion(x), impacts[k][i-11], 1.e-9)
    base = dispersion(series["p"])
    prior = series["nominal"][:14]
    initial = dispersion(prior)
    for t, z in aug["marks"].items():
        close((dispersion(prior+[z["spot"]])-initial)/base, z["score"], 1.e-9)
    for m, info in blocks.items():
        segment = [z for z in detail if z["month"] == m]
        for k, field in [("fixed_close", "change_next"), ("sep_close", "change_september"),
                         ("spot", "change_spot")]:
            value = sum(log(row[k]/segment[j][k]) for j, row in enumerate(segment[1:]))
            close(value, info[field], 1.e-11)
        expiry = deliveries[code(m)]["last_trade"]
        require(days[days.index(expiry)+3] == deliveries[code(m)]["last_delivery"] and
                all(v["expiry_rule_proxy"] == expiry for (day, contract), v in market.items()
                    if contract == code(m)), "Independent delivery calendar")
    for z in detail:
        first = z["earliest_full_session_passed"].split("|")
        for event, info in clocks.items():
            stamp = info["release"]
            assumed = stamp if len(stamp) > 10 else stamp+" 23:59"
            close(float(event in first), float(assumed < z["day"]+" 09:00"))


def validate(result):
    check_hashes(result, FILES)
    parent = read(ms.OUT)
    check_hashes(parent, ms.FILES)
    catalog = src.catalogue()
    require(result["plan"] == read(SPEC) and result["companies"] == src.companies(), "Design")
    require(list(result["clocks"]) == list(src.EVENTS), "Event coverage")
    for k, (name, description, refers) in src.EVENTS.items():
        z = result["clocks"][k]
        require(z["source"] == name and z["release"] == catalog[name]["dated"] and
                z["refers_to"] == refers and z["note"] == description, "Clock provenance")
        if z["first_full"]:
            require(z["first_full"] >= z["release"][:10], "No anticipation")
    require(result["clocks"]["conditional"]["first_full"] == "2025-08-04" and
            result["clocks"]["confirmation"]["first_full"] == "2025-08-11" and
            result["clocks"]["appraisal"]["first_full"] is None and
            result["clocks"]["ore_review_discussed"]["first_full"] == "2025-07-15", "Trading hours")
    for k in SERIES:
        terms = result["increments"][k]
        require(len(terms) == 4 and min(terms) >= 0. and sum(terms) <= 1., "SS contributions")
        if k != "nominal":
            close(sum(terms), 1-parent["shares"]["monthly"][9][k][0], 1.e-11)
    x = result["august"]
    z = x["marks"]
    require(list(z) == STEPS, "Day cuts")
    close(sum(x["ledger"]), result["increments"]["p"][-1], 1.e-11)
    close(x["ledger"][0]+x["ledger"][1], z["2025-08-08"]["score"], 1.e-11)
    close(sum(x["ledger"][:3]), z["2025-08-11"]["score"], 1.e-11)
    close(sum(x["ledger"][:4]), z[STEPS[-1]]["score"], 1.e-11)
    close(x["price_only"]["p"]["end_ratios"][STEPS[-1]],
          parent["transfer"]["monthly"]["whole"][9]["p"], 1.e-10)
    close(result["blocks"]["2025-08"]["change_next"], z[STEPS[-1]]["september"], 1.e-11)
    for m in [*TAIL, "2025-09"]:
        b, a = result["blocks"][m], result["delivery"][code(m)]
        r, f = src.DELIVERY[code(m)]
        require(b["target"] == "LC25"+str(int(m[-2:])+1).zfill(2) and b["sessions"] > 10,
                "Held maturity")
        require(b["end"] == a["last_trade"] < a["last_delivery"] and
                (r, f, r+f) == (a["regular"], a["efp"], a["sum"]), "Delivery dates")
    require(len(result["blocks"]) == len(result["delivery"]) == 5 and
            result["calendar_count"] == 1+sum(t["sessions"]-1 for t in result["blocks"].values()),
            "Daily coverage")
    for k in ("p", "nominal"):
        item = x["price_only"][k]
        high = item["interval"][1]
        b = parent["transfer"]["monthly"]["whole"][9]["p_min"]
        for day, ratio in item["end_ratios"].items():
            require((z[day]["spot"] > high) == (ratio < b) == (day in item["above"]),
                    "Price-only comparison")
    quantities = result["salt"]
    require(0 < quantities["july_aug_cover"] < 1 and 0 < quantities["q2_q3_cover"] < 1 and
            min(quantities[k] for k in ["july_aug_floor_with_rounding", "q2_q3_floor_with_rounding"]) > 0,
            "Residual")
    require(result["survey"]["count"] == 12 and result["survey"]["same_direction"] == 12 and
            [(a["month"], a["route"]) for a in result["survey"]["outside"]] == [("2025-07", "salt")],
            "Vintage disagreements")
    return result


def run(base, evidence, out):
    private_directory(out)
    parent = ms.validate(read(ms.OUT))
    catalog = src.verify(evidence)
    data = source(base)
    spot, warrants, _, days, sessions, panel, _, series, cpi = data
    clocks = src.timeline(catalog, days)
    detail, blocks = trace(data, clocks)
    impacts = {k: sequential(x) for k, x in series.items()}
    floor = parent["transfer"]["monthly"]["whole"][9]["p_min"]
    aug = august(detail, series, cpi, floor)
    physical = src.physical(panel)
    survey, records = src.survey(panel)
    deliveries = src.deliveries(warrants, sessions)
    independent(data, impacts, aug, detail, deliveries, blocks, clocks)
    scales = [{"month": DATES[i+1], **{k: float(z[i]) for k, z in series.items()}} for i in range(15)]
    flags = [{"day": k, "spot_available": k in spot} for k in days if "2025-04-15" <= k <= "2025-09-12"]
    require(all(z["spot_available"] for z in flags), "Market calendar")
    result = dict(plan=read(SPEC), sha256_lf=fingerprints(FILES),
                  supplement="Following the first chronological reconstruction, compare cumulative "
                             "nominal log moves with the size allowed for the original last monthly "
                             "change by the 138 price-only outer interval. The CPI-based comparison "
                             "uses ex post history. No interim change substitutes for a monthly return.",
                  clocks=clocks, increments=impacts, august=aug, blocks=blocks, companies=src.companies(),
                  salt=physical, survey=survey, delivery=deliveries, calendar_count=len(flags))
    return finish(out, validate(result), {"windows.csv": detail, "updates.csv": scales, "survey.csv": records})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("base", "evidence", "out"):
        cli.add_argument("--"+arg, type=Path)
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    if args.out is None:
        require(not args.publish and not args.base, "Need a new output directory")
        validate(read(OUT))
        if args.evidence:
            src.verify(args.evidence)
            print("Archived evidence verified. No private market replay.")
        else:
            print("Checked public identities and signatures only.")
    else:
        require(args.base and args.evidence, "Need licensed source tables and archive")
        result = run(args.base, args.evidence, args.out)
        if args.publish:
            write_json(OUT, result)
        print(result["calendar_count"], "sessions. Market and source records checked.")
