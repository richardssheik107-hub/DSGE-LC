"""Verify public provenance or replay local 35 kV industrial tariffs. No firm settlement is inferred."""

import argparse
import csv
import json
import re
from calendar import monthrange
from collections import Counter
from datetime import date, timedelta
from decimal import Decimal as D, ROUND_HALF_UP
from pathlib import Path

from mofcom_inputs import ROOT, digest, ensure, read, write_json, write_rows

REG = ROOT / "references/lc_phase1_power_supply_20261216.json"
META = ROOT / "docs/validation/lc_phase1_power_supply_20261216.json"
NOTES = "原图逐行摘录.csv"
FIELDS = "agent loss network system fund peak flat valley sharp demand capacity".split()
START = date(2022, 11, 1)
END = date(2025, 9, 30)
CONFLICT = ("SC", "2024-01")


def months():
    t = START
    while t <= END:
        last = t.replace(day=monthrange(t.year, t.month)[1])
        yield t.isoformat()[:7], t, last
        t = last + timedelta(days=1)


def provenance():
    files = (Path(__file__).resolve(), REG, Path(__file__).with_name("mofcom_inputs.py"))
    return {p.relative_to(ROOT).as_posix(): digest(p, True) for p in files}


def registry():
    reg = read(REG)
    periods = reg["periods"]
    files = reg["indexes"].copy()
    keys = [(p["grid"], p["month"]) for p in periods]
    expect = [("SC", m) for m, _, _ in months()] + [("DZ", m) for m in ("2023-12", "2024-01", "2024-02")]
    ensure(keys == expect, "monthly inventory")
    last = "2022-10-25"
    for p in periods:
        name = p["month"]
        ensure(p["last"][:7] == name and p["first"] <= p["last"], "effective period")
        if p["grid"] == "SC":
            ensure((date.fromisoformat(last) + timedelta(days=1)).isoformat() == p["first"], "gap")
            last = p["last"]
        if p["notice"]:
            ensure(date.fromisoformat(p["notice_date"]) <= date.fromisoformat(p["last"]), "notice")
            files.append(p["notice"])
        else:
            ensure(name == "2025-07" and p["notice_date"] is None, "unknown publication date")
        files.extend(p["tables"])
    ensure(last == END.isoformat() and len(files) == len({r["file"] for r in files}) == 98, "raw inventory")
    for r in files:
        ensure(Path(r["file"]).name == r["file"] and r["status"] == 200 and r["bytes"] > 0, "file")
        host = "dzepc.com.cn" if r["file"].startswith("dz") else "scsdjt.com"
        ensure(r["url"].startswith("https://www." + host + "/"), "issuer")
        ensure(re.fullmatch("[0-9a-f]{64}", r["sha256"]), "digest")
    hashes = {r["file"]: r["sha256"] for r in files}
    ensure(len(set(hashes.values())) == len(files) - 2, "unexpected duplicate")
    for n in (1, 2):
        ensure(hashes[f"2024-01_{n}.jpg"] == hashes[f"2023-12_{n}.jpg"], "wrong-month attachment")
    return periods, files


def pdf_rows(file, period):
    import pdfplumber  # local replay only, tested with 0.11.10

    with pdfplumber.open(file) as doc:
        ensure(len(doc.pages) == 2, "table count")
        for i, page in enumerate(doc.pages, 1):
            text = re.sub(r"\s+", "", page.extract_text())
            ensure("四川省省属地方电网" in text and ("执行1.5倍" in text[:80]) == (i == 2), "issuer/category")
            dates = [date(*map(int, x)).isoformat() for x in re.findall(r"(\d+)年(\d+)月(\d+)日", text)[:2]]
            ensure(dates == [period["first"], period["last"]], f"{file.name} period")
            t = [[re.sub(r"\s+", "", x or "") for x in row] for row in page.extract_table()]
            head, common, row = t[0], t[3], t[7]
            j = next(k for k, v in enumerate(head) if "系统运行费" in v)
            ensure(t[6][1] == "两部制" and row[2] == "35千伏" and "输配" in head[5], "35 kV")
            ensure(head[3].startswith("代理购电") and "线损" in head[4] and "基金" in head[j + 1], "fees")
            ensure(t[2][-5:-2] == ["高峰时段", "平段", "低谷时段"], "time of use")
            sharp = row[-6] if "尖峰" in t[2][-6] else ""
            values = [*common[3:5], row[5], *common[j:j + 2], *row[-5:-2], sharp, *row[-2:]]
            yield dict(file=file.name, table=i, **dict(zip(FIELDS, values, strict=True)))


def check_prices(r):
    # Before June 2023, line loss and system operation were not separate columns.
    early = r["month"] < "2023-06"
    for k in ("loss", "system"):
        ensure((r[k] == "") == early, "unreported component")
    v = {k: D(r[k]) for k in FIELDS if r[k] != ""}
    flat = v["flat"]
    total = sum(v.get(k, 0) for k in FIELDS[:5])
    ensure(total.quantize(flat, rounding=ROUND_HALF_UP) == flat, f"components {r['file']}")
    ensure(v["peak"] > flat > v["valley"] > 0 and v.get("sharp", v["peak"]) >= v["peak"], "time order")
    ensure(abs(v["peak"] + v["valley"] - 2 * flat) <= D(1).scaleb(flat.as_tuple().exponent), "midpoint")
    ensure(v["capacity"] > 0 and v["demand"] > 0, "capacity charges")


def extract(home, periods, files):
    for item in files:
        path = home / item["file"]
        ensure(path.stat().st_size == item["bytes"] and digest(path) == item["sha256"], path.name)
    ensure(digest(home / NOTES) == read(REG)["transcription_sha256"], "transcription")
    with (home / NOTES).open(encoding="utf-8-sig") as f:
        notes = {r["file"]: r for r in csv.DictReader(f)}
    rows = []
    for p in periods:
        month = p["month"]
        if (p["grid"], month) == CONFLICT:
            continue
        names = [v["file"] for v in p["tables"]]
        if len(names) == 1:
            items = list(pdf_rows(home / names[0], p))
        else:
            if month == "2023-11":  # the 1.5x schedule appears first in the HTML
                names.reverse()
            items = [notes.pop(n) for n in names[:2]]
        for tab, item in enumerate(items, 1):
            ensure(int(item["table"]) == tab, "schedule order")
            r = {k: p[k] for k in ("grid", "month", "first", "last", "notice_date")}
            r.update(item)
            r["table"] = tab
            check_prices(r)
            rows.append(r)
    ensure(not notes and len(rows) == 74, "extract count")
    rates = {(r["grid"], r["month"], r["table"]): r for r in rows}
    for m in ("2023-12", "2024-02"):
        for tab in (1, 2):
            a, b = (rates[grid, m, tab] for grid in ("SC", "DZ"))
            ensure(all(D(a[k] or 0) == D(b[k] or 0) for k in FIELDS), "boundary cross-check")
    return rows


def calendar(rows, tab):
    for month, a, b in months():
        record = dict(month=month, table=tab)
        for grid in ("SC", "DZ"):
            hits = []
            for r in rows:
                if r["grid"] != grid or r["table"] != tab:
                    continue
                start = max(a, date.fromisoformat(r["first"]))
                end = min(b, date.fromisoformat(r["last"]))
                if start <= end:
                    hits.append((r, 1 + (end - start).days))
            n = sum(days for _, days in hits)
            ensure(not n or n == b.day, "partial or overlapping days")
            record[grid + "_days"] = "+".join(f"{r['month']}*{d}" for r, d in hits)
            record[grid + "_flat_cny_kwh"] = (
                (sum(D(r["flat"]) * d for r, d in hits) / n).quantize(D("0.000000001")) if n else None
            )
        yield record


def replay(home, out):
    periods, files = registry()
    rows = extract(home, periods, files)
    panel = [r for t in (1, 2) for r in calendar(rows, t)]
    out.mkdir(parents=True, exist_ok=False)
    write_rows(out / "35千伏两部制分项与分时价格.csv", rows)
    write_rows(out / "平段按执行日数加权_分电网.csv", panel)
    data = {
        "sha256_lf": provenance(),
        "raw_files": len(files),
        "periods_including_conflict": len(periods),
        "schedules_by_grid": dict(Counter(r["grid"] for r in rows)),
        "verified_components_and_tou": len(rows),
        "pdf_rows": sum(r["file"].endswith(".pdf") for r in rows),
        "transcribed_image_rows": sum(not r["file"].endswith(".pdf") for r in rows),
        "rejected_duplicate_images": ["2024-01_1.jpg", "2024-01_2.jpg"],
        "matching_adjacent_months": ["2023-12", "2024-02"],
        "months_by_grid": {g: sum(r[g + "_flat_cny_kwh"] is not None for r in panel[:35]) for g in ("SC", "DZ")},
        "missing_sc": [r["month"] for r in panel[:35] if r["SC_flat_cny_kwh"] is None],
        "two_period_calendar_months": [r["month"] for r in panel[:35] if "+" in r["SC_days"]],
        "unknown_notice": [p["month"] for p in periods if not p["notice_date"]],
        "late_notice": [p["month"] for p in periods if (p["notice_date"] or "") > p["first"]],
        "grids_pooled": False,
        "firm_settlement_verified": False,
        "local_sha256": {f.name: digest(f) for f in sorted(out.glob("*.csv"))},
    }
    write_json(out / "电价复核.json", data)
    return data


def verify():
    periods, files = registry()
    data = read(META)
    ensure(data["sha256_lf"] == provenance(), "source hash")
    ensure((data["raw_files"], data["periods_including_conflict"]) == (len(files), len(periods)), "source count")
    ensure(data["rejected_duplicate_images"] == ["2024-01_1.jpg", "2024-01_2.jpg"], "duplicates")
    ensure(data["unknown_notice"] == ["2025-07"] and data["late_notice"] == ["2023-02"], "dates")
    ensure(data["schedules_by_grid"] == {"SC": 68, "DZ": 6}, "schedules")
    counts = data["verified_components_and_tou"], data["pdf_rows"], data["transcribed_image_rows"]
    ensure(counts == (74, 40, 34), "rows")
    ensure(data["months_by_grid"] == {"SC": 34, "DZ": 3} and data["missing_sc"] == ["2024-01"], "coverage")
    ensure(data["two_period_calendar_months"] == [m for m, _, _ in months() if m < "2023-05"], "cross-month")
    ensure(data["matching_adjacent_months"] == ["2023-12", "2024-02"], "paired control")
    ensure(not data["grids_pooled"] and not data["firm_settlement_verified"], "scope")
    ensure(len(data["local_sha256"]) == 2 and all(
        re.fullmatch("[0-9a-f]{64}", x) for x in data["local_sha256"].values()
    ), "replay hashes")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    ensure(bool(args.home) == bool(args.out), "supply both --home and --out")
    proof = verify()
    if args.home:
        ensure(replay(args.home, args.out) == proof, "archive replay differs")
    print(json.dumps(dict(months=proof["months_by_grid"], raw_rechecked=bool(args.home))))
