"""Replay the two MOFCOM public chart queries, or check the archived national weekly input panel."""

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import time
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_HALF_UP
from decimal import Decimal as D
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / "references/lc_phase1_mofcom_20261216.json"
META = ROOT / "docs/validation/lc_phase1_mofcom_20261216.json"
CAL = ROOT / "docs/validation/lc_phase1_mofcom_schedule_20261216.csv"
SITE = "https://cif.mofcom.gov.cn/cif/"
URL = SITE + "getWeekLineChart2019.fhtml"
SERIES = {"ash": ("纯碱", 10770025), "acid": ("硫酸", 10770024)}
FIRST, LAST = "2022-11-01", "2025-09-30"


def ensure(ok, message):
    if not ok:
        raise ValueError(message)


def digest(file, normalize=False):
    data = file.read_bytes()
    return hashlib.sha256(data.replace(b"\r\n", b"\n") if normalize else data).hexdigest()


def read(file):
    return json.loads(file.read_text(encoding="utf-8-sig"))


def write_json(file, record):
    with file.open("x", encoding="utf8", newline="\n") as f:
        json.dump(record, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def write_rows(file, rows):
    with file.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def calendar(first=FIRST, last=LAST):
    start, end = map(date.fromisoformat, (first, last))
    t = start + timedelta(days=(4 - start.weekday()) % 7)
    while t <= end:
        yield t.isoformat()
        t += timedelta(days=7)


def queries():
    for key, (name, code) in SERIES.items():
        for year in (None, 2022, 2023, 2024, 2025):
            start = max(FIRST, f"{year}-01-01") if year else FIRST
            end = min(LAST, f"{year}-12-31") if year else LAST
            body = f"indexId={code}&startDate={start}&endDate={end}&flg=2"
            yield key + str(year or ""), name, code, start, end, body


def checked_registry():
    data = read(REG)
    archive = {r["key"]: r for r in data["archive"]}
    ensure(
        len(archive) == len(data["archive"]) == 10 and data["window"] == [FIRST, LAST], "dataset coverage"
    )
    for key, name, code, _, _, body in queries():
        series = data["series"][key.rstrip("0123456789")]
        ensure(
            series
            == {
                "code": code,
                "name": name,
                "unit": "元/吨",
                "title": f"全国{name}价格走势",
                "specified_grade": None,
                "page": SITE + f"html/dataCenter2021/index.html?jgsczlzdjc_jichuhuaxue_{code}",
            },
            "series metadata",
        )
        info = archive[key]
        ensure(
            info["url"] == URL and info["post"] == body and info["status"] == 200 and info["bytes"] > 0, key
        )
        ensure(
            datetime.fromisoformat(info["utc"]).utcoffset() == timedelta(0)
            and re.fullmatch("[0-9a-f]{64}", info["sha256"]),
            key,
        )
    return archive


def fetch(folder):
    """Use the published chart's read-only date and commodity fields, over verified HTTPS."""
    curl = shutil.which("curl.exe") or shutil.which("curl")
    ensure(curl, "curl is required only for fresh downloads")
    checked_registry()
    folder.mkdir(parents=True, exist_ok=False)
    for key, _, code, _, _, body in queries():
        origin = SITE + f"html/dataCenter2021/index.html?jgsczlzdjc_jichuhuaxue_{code}"
        path = folder / (key + ".response")
        result = subprocess.run(
            [
                curl,
                "--silent",
                "--show-error",
                "--proto",
                "=https",
                "--max-time",
                "30",
                "-e",
                origin,
                "--data",
                body,
                "-o",
                str(path),
                "-w",
                "%{http_code}",
                URL,
            ],
            check=True,
            capture_output=True,
        )
        status = int(result.stdout)
        md = {
            "key": key,
            "url": URL,
            "post": body,
            "utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "status": status,
            "bytes": path.stat().st_size,
            "sha256": digest(path),
        }
        write_json(folder / (key + ".json"), md)
        ensure(
            status == 200 and path.read_bytes().lstrip().startswith(b"{"), ("see raw response", key, status)
        )
        time.sleep(0.5)


def parse(raw, name, start, end):
    ensure(
        (raw["title"], raw["unit"], raw["startDate"], raw["endDate"])
        == (f"全国{name}价格走势", "元/吨", start, end),
        "wrong selector, unit or dates",
    )
    saved = {}
    last = None
    for day, row, tab in zip(calendar(start, end), raw["datas"], raw["table"], strict=True):
        ensure(day == row["DATADATE"] == tab["date"] and row["UNIT"] == "元/吨" and row["NAME"] == name, day)
        price = D(row["DATA"])
        ensure(price == D(tab["value"]) and price.is_finite() and price > 0, day)
        if last is None:
            ensure(tab["trend"] == tab["difference"] == "", "first change is undefined")
        else:
            change = price - last
            trend = (change * 100 / last).quantize(D(".01"), rounding=ROUND_HALF_UP)
            ensure(
                D(tab["difference"]) == change
                and tab["trend"].endswith("%")
                and D(tab["trend"][:-1]) == trend,
                day,
            )
        saved[day] = price
        last = price
    return saved


def inspect(folder):
    archive = checked_registry()
    rows = {}
    different = []
    for key, name, _, start, end, body in queries():
        path = folder / (key + ".response")
        md = read(folder / (key + ".json"))
        ensure(md["key"] == key and md["post"] == body and md["url"] == URL and md["status"] == 200, key)
        ensure(
            md["bytes"] == path.stat().st_size and md["sha256"] == digest(path), f"archive integrity {key}"
        )
        if digest(path) != archive[key]["sha256"] or md["bytes"] != archive[key]["bytes"]:
            different.append(key)
        rows[key] = parse(read(path), name, start, end)
    for k in SERIES:
        parts = {t: y for year in range(2022, 2026) for t, y in rows[k + str(year)].items()}
        ensure(parts == rows[k], f"year split mismatch {k}")
    return {k: rows[k] for k in SERIES}, different


def schedule():
    return [
        {"month": m, "fridays": n, "first": dates[0], "last": dates[-1], "first_publication": None}
        for m, n in Counter(t[:7] for t in calendar()).items()
        for dates in [[t for t in calendar() if t[:7] == m]]
    ]


def aggregate(series):
    weeks = [
        {"friday": t, "month": t[:7], **{k + "_cny_t": series[k][t] for k in SERIES}} for t in calendar()
    ]
    months = []
    for row in schedule():
        item = row.copy()
        for k in SERIES:
            val = [p for t, p in series[k].items() if t[:7] == row["month"]]
            ensure(len(val) == row["fridays"], "month incomplete")
            item[k + "_mean"] = sum(val) / len(val)
            item[k + "_last"] = val[-1]
        months.append(item)
    return weeks, months


def hashes():
    return {f.relative_to(ROOT).as_posix(): digest(f, True) for f in (Path(__file__).resolve(), REG, CAL)}


def replay(folder, out):
    values, changed = inspect(folder)
    weekly, monthly = aggregate(values)
    out.mkdir(parents=True, exist_ok=False)
    write_rows(out / "商务部全国周价.csv", weekly)
    write_rows(out / "商务部月内均价与月末周价.csv", monthly)
    same = {}
    for key in SERIES:
        v = list(values[key].values())
        same[key] = [t for t, x, y in zip(list(calendar())[1:], v[1:], v[:-1], strict=True) if x == y]
    result = {
        "base_commit": read(REG)["base_commit"],
        "sha256_lf": hashes(),
        "official_pages": [m["page"] for m in read(REG)["series"].values()],
        "command": "python scripts/lc_phase1/mofcom_inputs.py --fetch --originals local/weekly_raw --out local/weekly_checked",
        "archive_replay": "Repeat without --fetch using the original archive and a new output directory.",
        "weekly_stamp": "Friday, not a verified public release timestamp",
        "grade_verified": False,
        "used_for_dated_information": False,
        "firm_purchase_price": False,
        "original_quotes_retained_locally": True,
        "annual_segment_check": True,
        "chart_table_matches": len(SERIES) * len(weekly),
        "delta_and_pct_pairs": len(SERIES) * (len(weekly) - 1),
        "quotes_per_series": len(weekly),
        "first": weekly[0]["friday"],
        "last": weekly[-1]["friday"],
        "unchanged_week_on_week": same,
        "months": len(monthly),
        "four_friday_months": sum(r["fridays"] == 4 for r in monthly),
        "five_friday_months": sum(r["fridays"] == 5 for r in monthly),
        "missing_fridays": 0,
        "duplicates": 0,
        "raw_sha_changed": changed,
        "local_sha256": {p.name: digest(p) for p in sorted(out.glob("*.csv"))},
    }
    write_json(out / "核验.json", result)
    return result


def verify():
    checked_registry()
    r = read(META)
    ensure(r["sha256_lf"] == hashes(), "source changed")
    with CAL.open(encoding="utf-8-sig") as f:
        actual = list(csv.DictReader(f))
    ensure(actual == [{k: str(v or "") for k, v in row.items()} for row in schedule()], "calendar mismatch")
    ensure(r["months"] == 35 and r["four_friday_months"] == 23 and r["five_friday_months"] == 12, "counts")
    ensure(
        r["quotes_per_series"] == 152
        and r["chart_table_matches"] == 304
        and r["delta_and_pct_pairs"] == 302,
        "weekly checks",
    )
    ensure(
        not r["used_for_dated_information"] and not r["grade_verified"] and not r["firm_purchase_price"],
        "scope",
    )
    ensure(
        not r["raw_sha_changed"]
        and r["annual_segment_check"]
        and not r["duplicates"]
        and not r["missing_fridays"],
        "archived checks",
    )
    return r


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--originals", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    expected = verify()
    if args.fetch:
        ensure(args.originals and args.out, "use two new local paths for --fetch")
        fetch(args.originals)
    ensure(bool(args.originals) == bool(args.out), "need --originals and --out together")
    changed = None
    if args.originals:
        result = replay(args.originals, args.out)
        changed = result["raw_sha_changed"]
        ensure(
            result["local_sha256"] == expected["local_sha256"], "different data vintage; retain separately"
        )
        ensure(not changed, "source bytes have changed; see local record")
        ensure(result == expected, "unexpected summary change")
    print(
        json.dumps(
            {
                "registered": 10,
                "calendar_months": expected["months"],
                "raw_rechecked": bool(args.originals),
                "changed": changed,
            }
        )
    )
