"""Audit observation dates without backdating the current HS 283691 snapshot."""

import argparse
import json
import re
from calendar import monthrange
from datetime import date, datetime
from pathlib import Path
from statistics import median

from .record import (
    ROOT,
    audit,
    check_hashes,
    digest,
    fingerprints,
    finish,
    mapped,
    months,
    private_directory,
    read,
    require,
)

SRC = ROOT / "references/lc_evidence_trade_dates_20261216.json"
CAT = ROOT / "references/lc_phase1_trade_extra_20261216.json"
FILES = [Path(__file__).resolve(), SRC, audit("external"), CAT, ROOT / "scripts/lc_phase1/trade_extra.py"]
OBS = months("2020-01", "2025-09")
HORIZONS = [0, 1, 2, 3, 6, 12, 18, 24, 30]
UN_FIRST = "New Data"
UN_REVISED = "Revised Data"
UN_WEIGHT = "Specific revision"
FIELDS = {
    "reporterCode": 156,
    "typeCode": "C",
    "freqCode": "M",
    "reporterDescription": "China",
    "currency": "USD",
    "importConvFactor": "1",
    "exportConvFactor": "1",
    "tradeSystem": "General",
    "importValuation": "CIF",
    "exportValuation": "FOB",
    "importPartnerCountry": "Origin",
    "exportPartnerCountry": "Last Known Destination",
}


def end_of_month(obs, after=0):
    y, m = map(int, obs.split("-"))
    require(1 <= m <= 12 and after >= 0, "Calendar")
    add, m = divmod(m - 1 + after, 12)
    return date(y + add, m + 1, monthrange(y + add, m + 1)[1])


def calendar(src):
    """Map announcement year to reference month, using the January exception explicitly."""
    schedule = {}
    for year, item in src["customs"].items():
        y = int(year)
        days = item["online_query_day_by_release_month"]
        require(len(days) == 12 and days[1] is None and item["jan_and_feb_in_march"], "Joint disclosure")
        for k, day in enumerate(days, 1):
            if k == 2:
                continue
            dt = date(y, k, day)
            ref = f"{y - 1}-12" if k == 1 else f"{y}-{k - 1:02}"
            for month in [f"{y}-01", ref] if k == 3 else [ref]:
                require(month not in schedule and end_of_month(month) < dt, "Announcement date")
                schedule[month] = (dt.isoformat(), item["evidence"])
    return schedule


def check_calendar(folder, src):
    from bs4 import BeautifulSoup

    for year, item in src["customs"].items():
        notice = (folder / item["notice"]).read_text(encoding="utf8")
        require(
            item["notice_number"] in notice and year + "年中国海关统计数据公布时间表" in notice, "Notice"
        )
        for f in item["table_copies"]:
            t = BeautifulSoup((folder / f).read_text(encoding="utf8"), "html.parser")
            tab = [
                [re.sub(r"\s+", "", x.get_text()) for x in row.select("td,th")] for row in t.select("tr")
            ]
            require(len(tab) == 13 and tab[0][3] == "在线查询数据", "Schedule header")
            for i, day in enumerate(item["online_query_day_by_release_month"], 1):
                row = tab[i]
                require(row[0] == f"{i}月", "Release month")
                if day is not None:
                    weekday = "一二三四五六日"[date(int(year), i, day).weekday()]
                    require(row[3] == f"{day}日星期{weekday}", "Online day and weekday")
                else:
                    require(i == 2 and row[3] in ("-", "–", "—"), "No February release")
            if f == "scp2023.html":
                require(
                    "3月20日开放1月和2月在线查询数据" in re.sub(r"\s+", "", t.get_text()), "March exception"
                )
        if item["local_pdf"]:
            blob = (folder / item["local_pdf"]).read_bytes()
            require(blob.startswith(b"%PDF-") and b"%%EOF" in blob[-256:], "Incomplete source PDF")


def get_events(p, obs, hs):
    """A dataset revision is not proof of a change to this commodity."""
    keys = {"period": int(obs.replace("-", "")), "reporterCode": 156, "typeCode": "C", "freqCode": "M"}
    require(all(p[k] == v for k, v in keys.items()) and p["notes"], "Metadata key")
    did = p["datasetCode"]
    require(type(did) is int and did > 0, "Use a lossless dataset ID")
    times = set()
    events = []
    for n in sorted(p["notes"], key=lambda x: x["publicationDate"]):
        require(
            n["datasetCode"] == did
            and n["period"] == keys["period"]
            and n["classificationCode"] == hs
            and all(n[k] == v for k, v in FIELDS.items()),
            "Dataset attributes",
        )
        stamp = n["publicationDate"]
        d = date.fromisoformat(n["publicationDateShort"])
        require(
            datetime.fromisoformat(stamp).date() == d and d > end_of_month(obs) and stamp not in times,
            "Event time",
        )
        times.add(stamp)
        kind = n["publicationNote"].split(":")[0]
        require(kind in (UN_FIRST, UN_REVISED, UN_WEIGHT), "Unclassified release")
        require(kind != UN_FIRST or not events, "New entry not first")
        require(("(net weight)" in n["publicationNote"]) == (kind == UN_WEIGHT), "Revision type")
        events.append(
            {
                "month": obs,
                "dataset_id_text": "UN-" + str(did),
                "classification": hs,
                "listed_day": d.isoformat(),
                "timestamp_as_listed": stamp,
                "kind": kind,
                "dataset_weight_note": int(kind == UN_WEIGHT),
                "days_after_month_end": (d - end_of_month(obs)).days,
            }
        )
    return events


def dates(obs, events, schedule, secondary):
    d, grade = schedule.get(obs, ("", "not_checked"))
    first = events[0]["listed_day"] if events else ""
    return {
        "month": obs,
        "reference_end": end_of_month(obs).isoformat(),
        "un_listed_events": len(events),
        "un_earliest_listed": first,
        "un_labeled_new": first if events and events[0]["kind"] == UN_FIRST else "",
        "un_latest_listed": events[-1]["listed_day"] if events else "",
        "un_dataset_weight_revision": int(any(t["dataset_weight_note"] for t in events))
        if events
        else None,
        "cn_schedule": d,
        "cn_evidence": grade,
        "cn_actual_release": "",
        "secondary_rounded_quantity": secondary.get(obs, ""),
        "historical_initial_value_verified": False,
    }


DATE_KEYS = (
    "cn_schedule",
    "un_earliest_listed",
    "un_labeled_new",
    "un_latest_listed",
    "secondary_rounded_quantity",
)


def mask(row, h):
    cutoff = end_of_month(row["month"], h).isoformat()
    fields = {k: (int(row[k] <= cutoff) if row[k] else None) for k in DATE_KEYS}
    return {
        "month": row["month"],
        "months_after": h,
        "cutoff": cutoff,
        **fields,
        "actual_first_release_value_usable": False,
    }


def counts(rows):
    out = {}
    for k in DATE_KEYS:
        eligible = [p for p in rows if p[k]]
        out[k] = {
            "covered": len(eligible),
            "by_horizon": [sum(mask(p, h)[k] for p in eligible) for h in HORIZONS],
        }
    return out


def ranges(nums):
    return [min(nums), median(nums), max(nums)]


def summary(rows):
    def delay(r, k):
        return (date.fromisoformat(r[k]) - end_of_month(r["month"])).days

    return {
        "coverage": counts(rows),
        "product_window": counts([row for row in rows if "2023-07" <= row["month"] <= "2025-08"]),
        "days_min_median_max": {k: ranges([delay(r, k) for r in rows if r[k]]) for k in DATE_KEYS[:4]},
        "multiple_notes": sum(p["un_listed_events"] > 1 for p in rows),
        "missing_new": [p["month"] for p in rows if p["un_earliest_listed"] and not p["un_labeled_new"]],
        "dataset_weight_revisions": [p["month"] for p in rows if p["un_dataset_weight_revision"]],
        "unknown_monthly_metadata": [p["month"] for p in rows if not p["un_earliest_listed"]],
    }


def group_dates(events):
    # Only dates and event type. No quantities, values or private observations.
    groups = {}
    for e in events:
        k = (e["listed_day"], e["kind"])
        groups.setdefault(k, []).append(e["month"])
    return [{"day": k[0], "kind": k[1], "months": sorted(groups[k])} for k in sorted(groups)]


def reconstruct(r, cal):
    """Rebuild all cutoffs from the grouped public calendar, independently of private data."""
    trace = {m: [] for m in OBS}
    for group in r["listed_groups"]:
        d = group["day"]
        kind = group["kind"]
        require(kind in (UN_FIRST, UN_REVISED, UN_WEIGHT) and group["months"], "Event group")
        for m in group["months"]:
            require(m in trace and date.fromisoformat(d) > end_of_month(m), "Event reference period")
            seq = trace[m]
            require(
                not seq or (seq[-1]["listed_day"] < d and kind != UN_FIRST), "Duplicate or late new release"
            )
            seq.append(
                {"month": m, "listed_day": d, "kind": kind, "dataset_weight_note": int(kind == UN_WEIGHT)}
            )
    all_events = [x for seq in trace.values() for x in seq]
    require(
        len(all_events) == r["events"] and group_dates(all_events) == r["listed_groups"], "Grouped dates"
    )
    require(
        all(sum(e["kind"] == k for e in all_events) == v for k, v in r["event_counts"].items()),
        "Event types",
    )
    secondary = {"2025-09": r["local_secondary_quantity_day"]}
    return [dates(m, trace[m], cal, secondary) for m in OBS]


def check(r):
    check_hashes(r, FILES)
    src = read(SRC)
    requested = "https://comtradeapi.un.org/public/v1/getMetadata/C/M/HS?reporterCode=156&period="
    for name, periods in [("months202001_202509.json", OBS), ("example202201.json", ["2022-01"])]:
        require(
            src["files"][name]["url"] == requested + ",".join(k.replace("-", "") for k in periods),
            "Query periods",
        )
    for entry in src["files"].values():
        require(
            entry["url"].startswith("https://")
            and entry["http"] == 200
            and entry["bytes"] > 0
            and re.fullmatch(r"[a-f0-9]{64}", entry["sha256"])
            and datetime.fromisoformat(entry["finished_utc"]).tzinfo,
            "Metadata provenance",
        )
    cal = calendar(src)
    require(list(cal) == months("2022-12", "2025-11"), "Release years")
    require(
        r["periods"] == len(OBS)
        and r["mask_rows"] == len(OBS) * len(HORIZONS)
        and r["horizons"] == HORIZONS,
        "Audit coverage",
    )
    require(
        r["event_counts"] == {UN_FIRST: 59, UN_REVISED: 25, UN_WEIGHT: 12}
        and r["events"] == 96
        and r["classifications"] == {"H5": 24, "H6": 36}
        and r["conventions"] == FIELDS,
        "Event summary",
    )
    require(
        r["actual_vintages_verified"] == 0
        and not r["realtime_backtest"]
        and r["missing_new"] == ["2022-01"]
        and r["multiple_notes"] == 36
        and r["dataset_weight_revisions"] == months("2024-01", "2024-12")
        and r["unknown_monthly_metadata"] == months("2025-01", "2025-09"),
        "Missing vintages",
    )
    require(
        r["local_secondary_quantity_day"] == "2025-10-20"
        and cal["2025-09"][0] == r["local_secondary_quantity_day"],
        "Secondary observation",
    )
    for key, value in summary(reconstruct(r, cal)).items():
        require(r[key] == value, "Reconstructed " + key)
    require(r["purchase_dates_observed"] == 0, "Month of shipment does not date contracting")
    for part, periods, known in [
        ("coverage", OBS, [34, 60, 59, 60, 1]),
        ("product_window", months("2023-07", "2025-08"), [26, 18, 18, 18, 0]),
    ]:
        v = r[part]
        require(
            list(v) == list(DATE_KEYS) and [v[k]["covered"] for k in DATE_KEYS] == known,
            "Coverage by calendar",
        )
        for cell in v.values():
            vals = cell["by_horizon"]
            require(
                len(vals) == len(HORIZONS)
                and vals == sorted(vals)
                and vals[0] == 0
                and vals[-1] <= cell["covered"],
                "Cumulative dates",
            )
        expected = [
            sum(m in cal and date.fromisoformat(cal[m][0]) <= end_of_month(m, h) for m in periods)
            for h in HORIZONS
        ]
        require(v["cn_schedule"]["by_horizon"] == expected, "Schedule counts")
        for a, b in zip(
            v["un_latest_listed"]["by_horizon"], v["un_earliest_listed"]["by_horizon"], strict=True
        ):
            require(a <= b, "Earliest versus latest")
    require(
        set(r["local_sha256"]) == {"publication_dates.csv", "events.csv", "decision_mask.csv"}
        and all(re.fullmatch("[0-9a-f]{64}", x) for x in r["local_sha256"].values()),
        "Private table seals",
    )


def compute(home, metadata, out):
    from scripts.lc_phase1 import trade_extra

    src = read(SRC)
    for file, item in src["files"].items():
        f = metadata / file
        require(
            f.stat().st_size == item["bytes"] and digest(f) == item["sha256"], "Source changed: " + file
        )
    check_calendar(metadata, src)
    cal = calendar(src)
    data = read(metadata / "months202001_202509.json")
    single = read(metadata / "example202201.json")
    require(not data["error"] and len(data["data"]) == data["count"] == 60, "UN metadata rows")
    info = mapped(data["data"], "period")
    require(
        set(info) == {int(k.replace("-", "")) for k in OBS[:60]}
        and len({s["datasetCode"] for s in info.values()}) == 60,
        "UN metadata coverage",
    )
    require(
        not single["error"] and single["count"] == 1 and single["data"] == [info[202201]],
        "Independent period check",
    )
    raw = home / "补采_贸易分国别" / "原件"
    refs = mapped(trade_extra.check(), "file")
    for f in trade_extra.RELEASES:
        require(digest(raw / f) == refs[f]["sha256"], "Secondary date input")
    trade_extra.september(raw)
    secondary = {"2025-09": min(day for day, _ in trade_extra.RELEASES.values())}
    events = []
    dates_by_month = []
    by_class = {"H5": 0, "H6": 0}
    for obs in OBS:
        period = obs.replace("-", "")
        name = period + ".json"
        require(digest(raw / name) == refs[name]["sha256"], "Original trade query")
        values = trade_extra.read_api(read(raw / name), period, refs[name]["rows"])
        p = info.get(int(period))
        require(bool(values) == bool(p), "Metadata and observation coverage")
        daily = []
        if p:
            hs = "H5" if obs < "2022-01" else "H6"
            require(all(v["classificationCode"] == hs for v in values.values()), "HS version")
            by_class[hs] += 1
            daily = get_events(p, obs, hs)
            events.extend(daily)
        dates_by_month.append(dates(obs, daily, cal, secondary))
    masks = [mask(row, h) for row in dates_by_month for h in HORIZONS]
    result = {
        "sha256_lf": fingerprints(FILES),
        "periods": len(dates_by_month),
        "events": len(events),
        "event_counts": {k: sum(t["kind"] == k for t in events) for k in (UN_FIRST, UN_REVISED, UN_WEIGHT)},
        "classified_scope": "China monthly dataset dates, no HS-specific release inferred",
        "listed_groups": group_dates(events),
        "classifications": by_class,
        "conventions": FIELDS,
        "mask_rows": len(masks),
        "horizons": HORIZONS,
        **summary(dates_by_month),
        "local_secondary_quantity_day": secondary["2025-09"],
        "actual_vintages_verified": 0,
        "purchase_dates_observed": 0,
        "realtime_backtest": False,
    }
    finish(
        private_directory(out),
        result,
        {"publication_dates.csv": dates_by_month, "events.csv": events, "decision_mask.csv": masks},
    )
    check(result)
    return result


def verify():
    r = read(audit("trade_dates"))
    check(r)
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ["home", "metadata", "out"]:
        cli.add_argument("--" + k, type=Path)
    args = cli.parse_args()
    require(len({bool(v) for v in vars(args).values()}) == 1, "Provide all paths or none")
    r = compute(**vars(args)) if args.home else verify()
    print(
        json.dumps({k: r[k] for k in ("periods", "event_counts", "days_min_median_max", "product_window")})
    )
