"""Calendar-matched historical prediction of battery-grade domestic spot, never a trading backtest."""
import argparse
import json
import math
import re
from datetime import date, timedelta
from itertools import product
from pathlib import Path
from statistics import mean, median

from . import contract_audit as ca
from .record import (HERE, ROOT, VERIFY, check_hashes, close, digest, doc, fingerprints, finish,
                     mapped, measurement, months, private_directory, read, require, rows)

SPEC = HERE / "settle_test_scope.json"
PLAN = read(SPEC)
REF = VERIFY / "lc_evidence_settle_test_20261219.json"
PHASE = VERIFY / "lc_evidence_phase1_20261217.json"
SUP = VERIFY / "lc_evidence_supplement_20261217.json"
BOOK = ROOT / "references/core_panel_verification_20261210.json"
FUT = ROOT / "references/lc_phase1_gfex_extra_20261216.json"
FILES = [Path(__file__).resolve(), SPEC, PHASE, SUP, BOOK, FUT, HERE / "contract_audit.py",
         ROOT / "scripts/verify_core_workbooks.py", doc("measurement"), doc("gfex_extra")]
TOL = PLAN["tolerance"]
MONTHS = months(*PLAN["delivery"])
HOLD = [m for m in MONTHS if m >= PLAN["holdout_start"]]


def original_spot(book, daily):
    """Column C in the source sheet. Never fall back to the adjoining industrial quote."""
    import openpyxl
    from scripts.verify_core_workbooks import observation_date

    require(digest(book) == read(BOOK)["sources"]["smm"]["sha256"], "Workbook fingerprint")
    workbook = openpyxl.load_workbook(book, read_only=True, data_only=True)
    result = {}
    try:
        sheet = workbook["SMM钴锂新能源价格"]
        seq = sheet.iter_rows(min_row=3, max_col=3, values_only=True)
        label = next(seq)[2]
        require(all(k in label for k in ("99.5%电池级", "国产", "元/吨")), "Spot grade")
        for _, stamp, x in seq:
            dt = observation_date(stamp)
            if dt is None:
                continue
            day = dt.isoformat()[:10]
            if min(daily) <= day <= max(daily):
                require(day not in result and x > 0, "Duplicated or invalid spot")
                close(float(x), daily[day])
                result[day] = float(x)
    finally:
        workbook.close()
    require(result.keys() == daily.keys(), "Spot calendar")
    return result


def original_bars(folder, bars):
    """Independently read all registered daily snapshots over the frozen sample."""
    spec = read(FUT)
    sources = mapped(spec["files"], "name")
    checked = set()
    for code in sorted({c for c, _ in bars}):
        name = f"sina_{code.lower()}.txt"
        path = folder / name
        src = sources[name]
        require(digest(path) == src["sha256"] and src["url"].endswith("symbol=" + code), "Raw series")
        body = re.search(r"var _" + code.lower() + r"=\((\[.*\])\);", path.read_text("utf8"), re.S)
        require(body is not None, "Source syntax")
        for raw in json.loads(body[1]):
            d = raw["d"]
            if spec["sample"][0] <= d <= spec["sample"][1]:
                key = code, d
                require(key not in checked, "Repeated quote")
                checked.add(key)
                for col, field in [("c", "close_price"), ("s", "settlement_raw"), ("v", "volume")]:
                    close(float(raw[col]), float(bars[key][field]))
    require(checked == bars.keys(), "Daily coverage")


def evidence(home):
    folder = home / "缺口补采_20261217/期货与报价"
    sup = read(SUP)
    require(sup["baseline"] == digest(PHASE, True), "Release version")

    def table(name):
        return rows(folder / name, sup["tables_read_or_catalogued"]["期货与报价/" + name])

    docs = table("expiry_crosscheck.csv")
    for r in docs:
        require(Path(r["pdf"]).name == r["pdf"] and digest(folder / r["pdf"]) == r["sha256"],
                "Broker report")
        require(r["end_proxy"] == r["date"], "Unmatched end date")
    expiry = {(r["contract"], r["date"]) for r in docs}
    require(len(expiry) == 21, "Expiry count")
    quotes = ca.keymap(table("fixed39.csv"), "contract", "trade_date")
    require(all(r[k] == "True" for r in quotes.values()
                for k in ["same_5m", "same_volume", "same_close", "same_settlement_diagnostic"]),
            "Intraday reconciliation")
    return expiry, quotes, len(docs)


def load(home, book):
    folder = home / "补采_期货"
    meta = read(doc("gfex_extra"))
    require(digest(FUT, True) == meta["sha256_lf"][FUT.name], "Source register")
    bars = ca.keymap(rows(folder / "数据表/market.csv", meta["local_sha256"]["market.csv"]),
                     "contract", "trade_date")
    original_bars(folder, bars)
    days = sorted({d for _, d in bars})
    tape = measurement(home, "daily_local.csv", "计算结果")
    saved = {r["date"]: float(r["P"]) for r in mapped(tape, "date").values()
             if days[0] <= r["date"] <= days[-1] and r["P"]}
    require(sorted(saved) == days and len(days) == 535, "Spot and contract sessions")
    spot = original_spot(book, saved)
    expiry, ticks, documents = evidence(home)
    name = "合约配对.csv"
    prior = ca.keymap(rows(home / "第一阶段交付_20261217" / name, read(PHASE)["local_sha256"][name]),
                      "contract", "method")
    data, selected = [], set()
    for code, month, method, end, day in ca.calendar_pairs(days):
        old = prior.pop((code, method))
        require(old["month"] == month and old["date"] == day and old["end_proxy"] == end
                and (code, end) in expiry and code == "LC" + end[2:4] + end[5:7], "Specific maturity")
        if not day:
            require((code, method, old["status"]) == ("LC2403", "30d", "no_session_in_27_33"),
                    "Unexpected absent origin")
            continue
        key = code, day
        bar, tick = bars[key], ticks[key]
        selected.add(key)
        require(day[:7] == month and bar["expiry_rule_proxy"] == end and bar["settlement_flag"] == "in_range"
                and old["five_minute_match"] == "True" and tick["last_ts"][:10] == day
                and float(bar["volume"]) > 0 and day < end, "Dated trade or settlement")
        cutoff = (date.fromisoformat(day) + timedelta(days=1)).isoformat()
        h = (date.fromisoformat(end) - date.fromisoformat(day)).days
        window = days[days.index(end) - 4:days.index(end) + 1]
        require(int(bar["calendar_days_left"]) == int(old["days"]) == h and cutoff < window[0]
                and len(window) == 5, "Horizon")
        prices = dict(spot=spot[day], close=float(bar["close_price"]), settle=float(bar["settlement_price"]))
        for k, field in [("spot", "spot"), ("close", "close_price"), ("settle", "settlement_raw")]:
            close(prices[k], float(old[k]))
            close(prices[k], float(tick[field]))
        close(prices["settle"], float(bar["settlement_raw"]))
        data.append(dict(contract=code, month=end[:7], quote=method, day=day, cutoff=cutoff, end=end,
                         days=h, sessions=days.index(end) - days.index(day), start5=window[0],
                         expiry=spot[end], last5=mean(spot[d] for d in window), **prices))
    require(not prior and selected == ticks.keys() and len(data) == 41, "Quote coverage")
    return data, dict(spot_sessions=len(spot), contract_bars=len(bars), distinct_pairs=len(selected),
                      expiry_dates=len(expiry), broker_evidence_rows=documents,
                      unquoted=["LC2403/30d"], official_history=False, intraday_timing_verified=False)


def predict(spot, spread, rule, past):
    """Receive forecasts' inputs only. Never access the pending target."""
    if rule == "direct":
        return spot, spot + spread, 1.0
    require(len(past) >= PLAN["minimum_training"], "Too few matured contracts")
    spreads = [x for x, _ in past]
    outcomes = [y for _, y in past]
    x0, y0 = mean(spreads), mean(outcomes)
    if rule == "drift":
        slope = 1.0
    else:
        require(rule == "slope", "Forecast rule")
        denom = sum((x - x0) ** 2 for x in spreads)
        require(denom > 0, "Constant spread")
        slope = sum((x - x0) * (y - y0) for x, y in past) / denom
    return spot + y0, spot + y0 + slope * (spread - x0), slope


def forecasts(series, price, target, rule):
    require(all(x["cutoff"] < x["start5"] <= x["end"] and x["day"] < x["cutoff"] for x in series),
            "Target leak")
    require([x["day"] for x in series] == sorted({x["day"] for x in series})
            and [x["end"] for x in series] == sorted({x["end"] for x in series}), "Origin order")
    result = []
    for row in series:
        if rule != "direct" and row["month"] not in HOLD:
            continue
        history = [] if rule == "direct" else [x for x in series if x["end"] < row["day"]]
        past = [(x[price] - x["spot"], x[target] - x["spot"]) for x in history]
        base, added, slope = predict(row["spot"], row[price] - row["spot"], rule, past)
        require(min(base, added) > 0 and math.isfinite(base + added), "Forecast validity")
        result.append(dict(
            **{k: row[k] for k in ("contract", "month", "quote", "day", "cutoff", "end", "days", "sessions")},
            price=price, target=target, rule=rule, training="|".join(x["month"] for x in history),
            n_train=len(past), latest=history[-1]["end"] if past else "", slope=slope, spot=row["spot"],
            spread=row[price] - row["spot"], actual=row[target], base=base, added=added,
            gain=abs(base - row[target]) - abs(added - row[target]),
        ))
    return result


def sign(x):
    return int(x > TOL) - int(x < -TOL)


def summary(panel):
    require(panel, "No paired scores")
    first = panel[0]
    result = {k: first[k] for k in ("quote", "price", "target", "rule")}
    deltas = [r["gain"] for r in panel]
    wins = sum(sign(g) > 0 for g in deltas)
    losses = sum(sign(g) < 0 for g in deltas)
    result.update(
        n=len(panel), wins=wins, ties=len(panel) - wins - losses, losses=losses,
        mae_gain=mean(deltas), median_gain=median(deltas),
        days_min=min(r["days"] for r in panel), days_max=max(r["days"] for r in panel),
        sessions_min=min(r["sessions"] for r in panel), sessions_max=max(r["sessions"] for r in panel),
        n_train_min=min(r["n_train"] for r in panel), n_train_max=max(r["n_train"] for r in panel),
        overlap=sum(a["end"] > b["day"] for a, b in zip(panel, panel[1:])),
        touching=sum(a["end"] == b["day"] for a, b in zip(panel, panel[1:])),
    )
    for arm in ("base", "added"):
        err = [r[arm] - r["actual"] for r in panel]
        worst = max(range(len(panel)), key=lambda i: abs(err[i]))
        stats = dict(
            mae=mean(map(abs, err)), rmse=math.sqrt(mean(e ** 2 for e in err)), bias=mean(err),
            abs_log_x100=100 * mean(abs(math.log(r[arm] / r["actual"])) for r in panel),
            direction=sum(sign(r[arm] - r["spot"]) == sign(r["actual"] - r["spot"]) for r in panel),
            worst=panel[worst]["month"], maximum=abs(err[worst]),
        )
        result.update({arm + "_" + k: v for k, v in stats.items()})
    close(result["base_mae"] - result["added_mae"], result["mae_gain"])
    return result


def evaluate(data):
    results, scores, omissions = [], [], []
    common = set.intersection(*({r["month"] for r in data if r["quote"] == q} for q in PLAN["dates"]))
    for quote, price, target, rule in product(PLAN["dates"], PLAN["prices"], PLAN["targets"], PLAN["rules"]):
        series = [x for x in data if x["quote"] == quote]
        panel = forecasts(series, price, target, rule)
        results.extend(panel)
        test = [r for r in panel if r["month"] in HOLD]
        require([r["month"] for r in test] == HOLD, "Missing chronological holdout")
        scores.append(dict(sample="holdout", **summary(test)))
        if rule != "direct":
            continue
        for key, part in [
            ("development", [r for r in panel if r["month"] not in HOLD]),
            ("all", panel), ("common_delivery", [r for r in panel if r["month"] in common]),
        ]:
            scores.append(dict(sample=key, **summary(part)))
        for m in HOLD:
            omissions.append(dict(omit=m, **summary([r for r in test if r["month"] != m])))
        for parity, label in enumerate(["even", "odd"]):
            scores.append(dict(sample=label, **summary([r for r in test if int(r["month"][-2:]) % 2 == parity])))
    return results, scores, omissions


def primary(s):
    return (s["quote"], s["price"], s["target"], s["rule"]) == ("10th", "close", "expiry", "direct")


def report(scores, omissions):
    out = {k: [s for s in scores if s["sample"] == k] for k in
           ["holdout", "all", "development", "common_delivery", "even", "odd"]}
    direct = [s for s in out["holdout"] if s["rule"] == "direct"]
    parity = [s for s in out["even"] + out["odd"] if primary(s)]
    exc = [s["mae_gain"] for s in omissions if primary(s)]
    require((len(direct), len(parity), len(exc)) == (8, 2, len(HOLD)), "Incomplete screen")
    out["primary"] = next(x for x in direct if primary(x))
    out["omit_one"] = dict(
        min_gain=min(exc), max_gain=max(exc), positive=sum(x > TOL for x in exc),
        nonpositive_after_omitting=[s["omit"] for s in omissions if primary(s) and s["mae_gain"] <= TOL],
    )
    out["robust_direct"] = min([s["mae_gain"] for s in direct + parity] + exc) > TOL
    return out


def build(home, book):
    hashes = fingerprints(FILES)
    data, inputs = load(home, book)
    results, scores, omissions = evaluate(data)
    tables = {"dates.csv": data, "predictions.csv": results, "scores.csv": scores, "omit_one.csv": omissions}
    require(fingerprints(FILES) == hashes, "Inputs changed")
    return dict(sha256_lf=hashes, plan=PLAN, inputs=inputs, results=report(scores, omissions),
                rows={k: len(v) for k, v in tables.items()}, prospective=False,
                structural_fit=False, raw_values_published=False), tables


def verify():
    r = read(REF)
    check_hashes(r, FILES)
    s = r["results"]
    require(r["plan"] == PLAN and not r["prospective"] and not r["structural_fit"]
            and r["inputs"]["distinct_pairs"] == 39, "Study scope")
    require(len(s["holdout"]) == 24 and len(s["all"]) == 8 and s["primary"]["n"] == 9,
            "Coverage")
    for k in ["holdout", "all", "development", "common_delivery", "even", "odd"]:
        for row in s[k]:
            close(row["mae_gain"], row["base_mae"] - row["added_mae"])
            require(row["wins"] + row["ties"] + row["losses"] == row["n"], "Score totals")
    direct = [z for z in s["holdout"] if z["rule"] == "direct"]
    parity = [z for z in s["even"] + s["odd"] if primary(z)]
    omit = s["omit_one"]
    require((len(direct), len(parity)) == (8, 2) and
            s["primary"] == next(z for z in direct if primary(z)), "Main comparison")
    require(len(omit["nonpositive_after_omitting"]) + omit["positive"] == len(HOLD), "Omissions")
    require(s["robust_direct"] == (min([z["mae_gain"] for z in direct + parity]
                                      + [omit["min_gain"]]) > TOL), "Sensitivity screen")
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("home", "book", "out"):
        cli.add_argument("--" + name, type=Path)
    args = cli.parse_args()
    fields = [args.home, args.book, args.out]
    require(all(fields) or not any(fields), "Specify all paths or none")
    if args.out:
        info, files = build(args.home, args.book)
        audit = finish(private_directory(args.out), info, files)
        if REF.exists():
            require(read(REF) == audit, "Reproduction differs")
    else:
        audit = verify()
    print(audit["rows"], audit["results"]["primary"]["mae_gain"], audit["results"]["robust_direct"])
