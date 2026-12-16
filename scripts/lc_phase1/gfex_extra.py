"""Verify the public receipt for the LC extension or replay the local source snapshots.

See references/lc_phase1_gfex_extra_20261216.json for source scope and replay commands.
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

from mofcom_inputs import ROOT, digest, ensure, read, write_json, write_rows

FILE = "lc_phase1_gfex_extra_20261216.json"
REG, META = ROOT / "references" / FILE, ROOT / "docs/validation" / FILE
START, END, FIRST_WARRANT = "2023-07-21", "2025-09-30", "2023-12-06"
CODES = [f"LC{y}{m:02d}" for y in (24, 25, 26) for m in range(1, 10 if y == 26 else 13)]
FLOW = {"last": "lastWbillQty", "reg": "regWbillQty", "logout": "logoutWbillQty",
        "today": "wbillQty", "diff": "diff"}


def provenance():
    return {f.name: digest(f, True) for f in (REG, Path(__file__), Path(__file__).with_name("mofcom_inputs.py"))}


def sources(home=None):
    files = read(REG)["files"]
    ensure(len(files) == len({r["name"] for r in files}) == 41, "incomplete sources")
    for r in files:
        name, url = r["name"], r["url"]
        ensure(Path(name).name == name and url.startswith("https://"), "invalid source")
        ensure(re.fullmatch("[0-9a-f]{64}", r["sha256"]) and r["bytes"] > 0, "source metadata")
        ensure(datetime.fromisoformat(r["retrieved_utc"]).tzinfo is not None, "timestamp")
        if home is not None:
            ensure((home / name).stat().st_size == r["bytes"] and digest(home / name) == r["sha256"], name)
    return {r["name"]: r for r in files}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def quote(item):
    o, h, l, c, v, p, s = (float(item[k]) for k in "ohlcvps")
    ensure(all(i.is_integer() for i in (o, h, l, c, v, p, s)), "unexpected fractional field")
    ensure(0 < l <= min(c, o) <= max(c, o) <= h and v > 0 and min(p, s) >= 0, "bar")
    flag = "zero_missing" if s == 0 else ("outside_range" if not l <= s <= h else "in_range")
    return dict(open_price=int(o), high_price=int(h), low_price=int(l), close_price=int(c),
                volume=int(v), open_interest=int(p), settlement_raw=int(s),
                settlement_price=int(s) if s else None, settlement_flag=flag)


def market(home, files, daily):
    data, calendar = {}, set()
    for code in CODES:
        name = f"sina_{code.lower()}.txt"
        ensure(files[name]["url"].endswith("symbol=" + code), "symbol")
        text = (home / name).read_text("utf8")
        body = re.search(r"var _" + code.lower() + r"=\((\[.*\])\);", text, re.S)
        dates = []
        for item in json.loads(body[1]):
            d = date.fromisoformat(item["d"]).isoformat()
            calendar.add(d)
            if START <= d <= END:
                dates.append(d)
                data[code, d] = quote(item)
        ensure(dates == sorted(set(dates)) and [dates[0], dates[-1]] == files[name]["sample_span"], code)
    days = sorted(d for d in calendar if START <= d <= END)
    spot = {r["date"]: float(r["P"]) for r in rows(daily) if START <= r["date"] <= END and r["P"]}
    ensure(days == sorted(spot) and all(p > 0 for p in spot.values()), "spot date support")
    # Only dates from the post-sample bars enter the contractual maturity proxy.
    months = defaultdict(list)
    for d in sorted(calendar):
        months[d[:7]].append(d)
    panel, gaps, expiry = [], [], {}
    for code in CODES:
        m = f"20{code[2:4]}-{code[4:]}"
        e = expiry[code] = months[m][9]
        prev = f"{int(m[:4]) - 1}{m[4:]}"
        start = START if code <= "LC2407" else months[prev][10]
        for d in days:
            if start <= d <= e:
                key = dict(trade_date=d, contract=code, expiry_rule_proxy=e,
                           calendar_days_left=(date.fromisoformat(e) - date.fromisoformat(d)).days)
                if (code, d) in data:
                    panel.append(dict(key, **data[code, d]))
                else:
                    gaps.append(key)
    ensure(len(panel) == len(data), "unexpected out-of-grid quote")
    return days, spot, expiry, data, panel, gaps


def check_flow(r):
    ensure(all(type(r[k]) is int for k in FLOW), "noninteger warehouse field")
    ensure(min(r["last"], r["reg"], r["logout"], r["today"]) >= 0, "negative quantity")
    ensure(r["today"] - r["last"] == r["diff"] == r["reg"] - r["logout"], "warehouse identity")


def warrants(home, days):
    catalogue = (home / "99qh_stock.html").read_text("utf8")
    ensure('"productId":112,"qhExchangeName":"广州期货交易所","name":"碳酸锂","code":"LC"' in catalogue,
           "product mapping")
    totals, details, flows = {}, [], {}
    for n in (1, 2):
        raw = read(home / f"99qh_lc_list_{n}.json")
        page = raw["data"]
        ensure(raw["code"] == 0 and page["pages"] == 2 and page["pageNum"] == n, "pagination")
        for r in page["list"]:
            d = r["date"][:10]
            ensure(d not in totals and r["total"] >= 0, "duplicate day or negative stock")
            totals[d] = (r["total"], r["change"])
    ensure(len(totals) == page["total"], "incomplete list")
    for year in (2024, 2025):
        for d, raw in sorted(read(home / f"gh_days_{year}.json").items()):
            if not START <= d <= END:
                continue
            a = raw["summary"]["lc"]
            ensure(d == raw["data_date"] and d not in flows and a["code"] == "LC" and
                   a["variety"] == "碳酸锂" and raw["source"] in ("GFEX warehouse daily", "广州期货交易所 仓单日报"),
                   "mirror key")
            t = flows[d] = {k: a[v] for k, v in FLOW.items()}
            check_flow(t)
            wh = raw["details"]["lc"]
            ensure(len(wh) == len({r["warehouse"] for r in wh}), "warehouse keys")
            for r in wh:
                check_flow(r)
                details.append(dict(date=d, warehouse=r["warehouse"], **{k: r[k] for k in FLOW}))
            ensure(all(sum(r[k] for r in wh) == t[k] for k in FLOW), "warehouse totals")
    panel = reconcile(totals, flows, [d for d in days if d >= FIRST_WARRANT])
    news = (home / "em20231210.html").read_text("utf8")
    first = int(re.search(r"首批标准仓单于12月6日正式生成，首批标准仓单共(\d+)手", news)[1])
    last = (home / "cnfin_20250930.html").read_text("utf8")
    end = re.search(r"9月30日，广期所碳酸锂期货仓单(\d+)手，环比上个交易日增加(\d+)手", last)
    ensure(first == panel[0]["total"] and tuple(map(int, end.groups())) == totals[END], "press checks")
    return panel, details


def reconcile(totals, flows, days):
    ensure(sorted(totals.keys() | flows.keys()) == days, "missing or extra warrant day")
    panel = []
    for d in days:
        f = flows.get(d, {})
        if f:
            check_flow(f)
            pair = f["today"], f["diff"]
            ensure(totals.get(d, pair) == pair, "disagreeing warrant sources")
        else:
            pair = totals[d]
        if panel:
            ensure(pair[0] - panel[-1]["total"] == pair[1], "change does not telescope")
        panel.append(dict(date=d, total=pair[0], change=pair[1], fx168=d in totals, mirror=bool(f),
                          registrations=f.get("reg"), cancellations=f.get("logout")))
    return panel


def compare(pairs, data, expiry, spot, warrants):
    matches = []
    for r in rows(pairs):
        code, t = r["code"], r["t"]
        ensure(expiry[code] == r["end"], "maturity proxy")
        if not t:
            ensure(r["reason"] and not r["F"], "unexplained missing start")
            continue
        q = data[code, t]
        p, s = spot[t], q["settlement_price"]
        ensure(float(r["P"]) == p and float(r["F"]) == q["close_price"] and
               float(r["daily_vol"]) == q["volume"] and s is not None, "local pair")
        prior = max((w for w in warrants if w["date"] < t), key=lambda w: w["date"])
        matches.append(dict(contract=code, method=r["method"], date=t, expiry_rule_proxy=expiry[code],
                            spot=p, close=q["close_price"], settle=s, volume=q["volume"],
                            open_interest=q["open_interest"], close_minus_spot=q["close_price"] - p,
                            settle_minus_spot=s - p, prior_warrant_date=prior["date"], prior_warrants=prior["total"]))
    return matches


def replay(home, daily, pairs, out):
    files = sources(home)
    days, spot, expiry, data, bars, gaps = market(home, files, daily)
    ws, wh = warrants(home, days)
    matched = compare(pairs, data, expiry, spot, ws)
    launch = (home / "smm_launch.html").read_text("utf8")
    ensure("、".join(CODES[:6]) + "和LC2407" in launch and "2023-07-14" in launch, "listing")
    margin = re.search(r"上市首日，碳酸锂期货合约交易保证金水平为合约价值的(\d+)%", launch)
    launch_rows = [dict(announcement="2023-07-14", effective=START, contract=c,
                        launch_margin_pct=int(margin[1]), source="smm_launch.html") for c in CODES[:7]]
    last = {w["date"][:7]: w for w in ws}
    month_end = [dict(month=m, date=w["date"], registered_warrants=w["total"]) for m, w in last.items()]
    tables = dict(market=bars, missing_bars=gaps, warrants=ws, warehouses=wh, warrants_monthly=month_end,
                  paired_prices=matched, listing_margin=launch_rows)
    out.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        write_rows(out / (name + ".csv"), table)
    result = {
        "sha256_lf": provenance(), "files": len(files), "daily_sha256": digest(daily), "pairs_sha256": digest(pairs),
        "local_sha256": {p.name: digest(p) for p in sorted(out.glob("*.csv"))},
        "market": dict(start=days[0], end=days[-1], days=len(days), contracts=len(expiry), bars=len(bars),
                       gaps=len(gaps), settlement_zero_missing=sum(not r["settlement_price"] for r in bars),
                       zero_dates=sorted({r["trade_date"] for r in bars if not r["settlement_price"]}),
                       outside_range_retained=sum(r["settlement_flag"] == "outside_range" for r in bars)),
        "warrants": dict(start=ws[0]["date"], end=ws[-1]["date"], days=len(ws), months=len(last),
                         fx168=sum(w["fx168"] for w in ws), mirror=sum(w["mirror"] for w in ws),
                         overlap=sum(w["fx168"] and w["mirror"] for w in ws),
                         mirror_only=[w["date"] for w in ws if not w["fx168"]],
                         changes_checked=len(ws)-1, warehouse_rows=len(wh), warehouse_labels=len({w["warehouse"] for w in wh})),
        "pairs": dict(input=len(rows(pairs)), matched=len(matched), distinct_keys=len({(r["contract"], r["date"]) for r in matched}),
                      close_differs_from_settlement=sum(r["close"] != r["settle"] for r in matched),
                      strict_basis_sign_flip=sum(r["close_minus_spot"] * r["settle_minus_spot"] < 0 for r in matched)),
        "direct_gfex_archive": False, "margin_history_complete": False, "model_changed": False,
    }
    write_json(out / "checks.json", result)
    return result


def verify():
    result = read(META)
    ensure(result["sha256_lf"] == provenance() and result["files"] == len(sources()), "provenance")
    m, w, p = (result[k] for k in ("market", "warrants", "pairs"))
    ensure((m["start"], m["end"], m["days"], m["contracts"], m["bars"], m["gaps"]) ==
           (START, END, 535, 33, 6119, 8), "market coverage")
    ensure(m["settlement_zero_missing"] == 12 and m["zero_dates"] == ["2024-09-25"] and
           m["outside_range_retained"] == 36, "settlement exceptions")
    ensure(w["start"] == FIRST_WARRANT and w["end"] == END and w["months"] == 22 and
           w["days"] == w["changes_checked"] + 1 == w["fx168"] + w["mirror"] - w["overlap"] == 443 and
           w["mirror"] - w["overlap"] == len(w["mirror_only"]) == 7 and w["warehouse_rows"] == 5657, "warrants")
    ensure((p["input"], p["matched"], p["distinct_keys"], p["close_differs_from_settlement"]) ==
           (42, 41, 39, 38), "paired support")
    ensure(not any(result[k] for k in ("direct_gfex_archive", "margin_history_complete", "model_changed")), "scope")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("home", "daily", "pairs", "out"):
        parser.add_argument("--" + option, type=Path)
    args = vars(parser.parse_args())
    expected = verify()
    if any(args.values()):
        ensure(all(args.values()), "provide --home, --daily, --pairs and --out for replay")
        ensure(replay(**args) == expected, "snapshot replay mismatch")
    print(json.dumps(dict(metadata_checked=True, local_replay=bool(args["home"]), direct_gfex_archive=False)))
