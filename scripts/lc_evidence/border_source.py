"""Read the original trade, parity and price observations on their own calendars."""

from collections import defaultdict
from datetime import date
from statistics import mean

from .record import (
    HERE,
    ROOT,
    VERIFY,
    close,
    digest,
    doc,
    mapped,
    measurement,
    months,
    read,
    require,
    rows,
)

API = ROOT / "references/lc_phase1_trade_extra_20261216.json"
WORK = ROOT / "references/core_panel_verification_20261210.json"
PARITY = VERIFY / "official_auxiliary_replay_20261210.json"
FILES = [
    HERE / "border_source.py",
    API,
    WORK,
    PARITY,
    doc("measurement"),
    doc("trade_extra"),
    ROOT / "scripts/lc_phase1/trade_extra.py",
    ROOT / "scripts/verify_core_workbooks.py",
    ROOT / "docs/06_equation_chain.md",
]
ALL = months("2020-01", "2025-08")
UN = ALL[:60]
BOOK = ALL[2:]


def un_flows(home):
    from scripts.lc_phase1 import trade_extra

    prior = read(doc("trade_extra"))
    require(digest(API, True) == prior["registry_sha256"], "UN catalogue")
    csv_file = "分国别与世界合计.csv"
    table = rows(home / "补采_贸易分国别" / "数据表" / csv_file, prior["local_sha256"][csv_file])
    saved = {(r["month"], r["flow"]): r for r in table if r["scope"] == "world"}
    require(len(saved) == 120, "Two gross flows")
    refs = mapped(trade_extra.check(), "file")
    raw = home / "补采_贸易分国别" / "原件"
    data = {}
    for month in UN:
        period = month.replace("-", "")
        filename = period + ".json"
        src = raw / filename
        require(digest(src) == refs[filename]["sha256"], "Original UN data")
        series = trade_extra.read_api(read(src), period, refs[filename]["rows"])
        rec = {}
        for flow, side, field in [("M", "m", "cifvalue"), ("X", "x", "fobvalue")]:
            r = series[flow, 0]
            row = saved[month, flow]
            require(
                r[field] == r["primaryValue"] and min(r[field], r["netWgt"], r["altQty"]) > 0,
                "Monthly valuation basis or quantity",
            )
            require(
                r["isAltQtyEstimated"] is False and type(r["isNetWgtEstimated"]) is bool,
                "Estimated weights",
            )
            for k in ["primaryValue", "netWgt", "altQty"]:
                close(r[k], float(row[k]), 1e-6)
            rec.update(
                {
                    side: r["netWgt"] / 1000,
                    side + "_alt": r["altQty"] / 1000,
                    side + "_v": r[field],
                    side + "_estimated": r["isNetWgtEstimated"],
                }
            )
        data[month] = rec
    require(
        sum(v["m_estimated"] + v["x_estimated"] for v in data.values()) == prior["world_estimated"],
        "Net weight flags",
    )
    return data


def conversion(fx):
    import openpyxl

    meta = read(PARITY)
    [item] = [p for p in meta["raw_checks"] if p["raw_file"].endswith("rmb_parity_1994_2025.xlsx")]
    file = fx.parent / item["raw_file"]
    require(digest(file) == item["sha256"], "SAFE historical parity archive")
    workbook = openpyxl.load_workbook(file, read_only=True, data_only=True)
    values = {}
    try:
        sheet = workbook.active
        pairs = sheet.iter_rows(max_col=2, values_only=True)
        require(next(pairs) == ("日期", "美元"), "USD quotation")
        for dt, number in pairs:
            if str(dt)[:7] in UN:
                day = date.fromisoformat(str(dt)).isoformat()
                require(day not in values and float(number) > 0, "Dated parity")
                values[day] = float(number) / 100
    finally:
        workbook.close()

    def previous(key, label):
        fname = "usd_cny_cfets_pbc_" + key + ".csv"
        [info] = [r for r in meta["normalized_files"] if r["path"].endswith("/" + fname)]
        return mapped(rows(fx / fname, info["sha256"]), label)

    days = previous("daily", "date")
    monthly = previous("monthly", "month")
    require(set(values) == {d for d in days if d[:7] in UN}, "Parity coverage")
    stats = {}
    for day, z in values.items():
        close(z, float(days[day]["cny_per_usd"]))
    for month in UN:
        v = [values[d] for d in sorted(values) if d[:7] == month]
        prev = monthly[month]
        require(len(v) == int(prev["n_numeric"]), "Daily rate count")
        close(mean(v), float(prev["mean"]))
        close(v[-1], float(prev["last_observation"]))
        stats[month] = {"mean": mean(v), "low": min(v), "high": max(v), "last": v[-1]}
    return values, stats


def book_trade(row):
    # Original workbook uses CNY 10,000 units, tonnes and CNY 10,000/tonne.
    x, xv, xp, m, mv, mp, net, total = map(float, row)
    require(min(x, xv, xp, m, mv, mp) > 0, "Workbook units")
    close(mv - xv, total, 1e-6)
    close(mv / m, mp)
    inferred = xv / xp
    close(inferred, m - net, 1e-6)
    return {
        "m": m,
        "x": x,
        "m_v": mv * 1e4,
        "x_v": xv * 1e4,
        "net_t": net,
        "net_cny": total * 1e4,
        "x_from_price": inferred,
        "x_gap": x - inferred,
        "x_inconsistent": abs(x - inferred) > 1e-6,
    }


def workbook_inputs(path):
    import openpyxl

    from scripts.verify_core_workbooks import observation_date

    require(digest(path) == read(WORK)["sources"]["smm"]["sha256"], "Licensed workbook SHA")
    w = openpyxl.load_workbook(path, read_only=True, data_only=True)
    quotes = {}
    trades = {}
    combined = []
    try:
        sheet = w["SMM钴锂新能源价格"]
        it = sheet.iter_rows(min_row=3, max_col=4, values_only=True)
        labels = next(it)
        require(
            "99.5%电池级" in labels[2]
            and "99.2%工业零级" in labels[3]
            and all("国产" in v and "元/吨" in v for v in labels[2:]),
            "Domestic product basis",
        )
        for _, when, battery, industrial in it:
            stamp = observation_date(when)
            if stamp is None or stamp.isoformat()[:7] not in ALL:
                continue
            day = stamp.isoformat()[:10]
            require(day not in quotes and min(battery, industrial) > 0, "Two domestic quotes")
            quotes[day] = (float(battery), float(industrial))
        sheet = w["中国碳酸锂进出口数据"]
        it = sheet.iter_rows(min_row=3, max_col=10, values_only=True)
        labels = next(it)
        require(
            all(
                s in a
                for s, a in zip(
                    (
                        "出口量（吨）",
                        "出口金额（万元）",
                        "出口单价（万元/吨）",
                        "进口量（吨）",
                        "进口金额（万元）",
                        "进口单价（万元/吨）",
                        "净进口量（吨）",
                        "净进口金额（万元）",
                    ),
                    labels[2:],
                    strict=True,
                )
            ),
            "Trade columns",
        )
        for row in it:
            if str(row[1]).strip() == "2020/01~02":
                combined.append(book_trade(row[2:]))
                continue
            stamp = observation_date(row[1])
            if stamp is None or stamp.isoformat()[:7] not in ALL:
                continue
            key = stamp.isoformat()[:7]
            require(key not in trades, "Workbook month")
            trades[key] = book_trade(row[2:])
    finally:
        w.close()
    require(sorted(trades) == BOOK and len(combined) == 1, "Separate Jan-Feb reporting")
    require([m for m in BOOK if trades[m]["x_inconsistent"]] == ["2022-10"], "Unexplained revisions")
    return quotes, trades, combined[0]


def load(home, book, fx):
    pairs, parity = conversion(fx)
    api = un_flows(home)
    daily, trades, combined = workbook_inputs(book)
    saved_daily = mapped(measurement(home, "daily_local.csv", "计算结果"), "date")
    saved_month = mapped(measurement(home, "months_local.csv", "计算结果"), "month")
    require({day for day, v in saved_daily.items() if v["P"] and day[:7] in ALL} == set(daily), "Calendar")
    groups = defaultdict(list)
    for day in sorted(daily):
        b, i = daily[day]
        close(float(saved_daily[day]["P"]), b)
        close(float(saved_daily[day]["industrial"]), i)
        if day in pairs:
            close(pairs[day], float(saved_daily[day]["cny_per_usd"]))
        groups[day[:7]].append((b, i))
    p = {}
    for month in ALL:
        a, i = zip(*groups[month], strict=True)
        prior = saved_month[month]
        close(mean(a), float(prior["lc_spot_cny_t"]), 1e-6)
        require(len(a) == int(prior["lc_spot_quote_days"]), "Observation count")
        if month in trades:
            for key, unit in [("m", "M"), ("x", "X")]:
                close(trades[month][key], float(prior[unit]), 1e-6)
        p[month] = {
            "battery": mean(a),
            "technical": mean(i),
            "last": a[-1],
            "min": min(min(a), min(i)),
            "max": max(max(a), max(i)),
            "quotes": len(a),
            "output": float(prior["lc_output_total_t"]),
        }
        require(p[month]["output"] > 0, "Reference production")
    spot = {day for day in daily if day[:7] in UN}
    diff = {key: combined[key] - sum(api[z][key] for z in UN[:2]) for key in ("m", "x")}
    diff.update(
        {
            k + "_cny": combined[k] - sum(api[z][k] * parity[z]["mean"] for z in UN[:2])
            for k in ("m_v", "x_v")
        }
    )
    notice = {
        "monthly_book": len(trades),
        "combined_periods": 1,
        "apportioned": False,
        "paired_tonnes_agree": {key: abs(diff[key]) < 1e-6 for key in ("m", "x")},
        "un_months": len(api),
        "import_cif": len(api),
        "export_fob": len(api),
        "un_weight_flags": [sum(r[k + "_estimated"] for r in api.values()) for k in ("m", "x")],
        "un_both_unflagged": sum(not r["m_estimated"] and not r["x_estimated"] for r in api.values()),
        "un_alt_weight_flags": 0,
        "un_quote_days": len(spot),
        "un_fx_days": len(pairs),
        "common_days": len(spot & set(pairs)),
        "only_quote": sorted(spot - set(pairs)),
        "only_fx": sorted(set(pairs) - spot),
        "reported_export_exception": [k for k, v in trades.items() if v["x_inconsistent"]],
    }
    return (
        api,
        trades,
        parity,
        p,
        notice,
        [{"window": "2020-01..2020-02", **combined, **{"gap_" + k: v for k, v in diff.items()}}],
    )
