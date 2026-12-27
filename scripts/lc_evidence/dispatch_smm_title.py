"""Replay the signed SMM sector-ownership stock supplement, offline and in isolation."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
import json
from pathlib import Path

from . import supplement_20261227 as supplement
from .record import ROOT, digest, fingerprints, read, require, write_json


DEST = ROOT / "local/dispatch_20261227/smm_title"
INPUT = "03_smm/data.csv"
OWNERS = ("upstream", "cathode", "trade", "cells_other")
FIELDS = (*OWNERS, "total")
PREFIX = "lc_smm_ownership_"
WEEK = timedelta(days=7)
RETRACE_FROM = date(2026, 4, 30)
HOLIDAY_LABEL = date(2026, 10, 1)
SOURCE_NOTES = {
    "method": "https://news.smm.cn/gonggao/104096214",
    "scope": "https://news.smm.cn/news/104099265",
}
WINDOWS = (
    ("all_adjacent_labels", ()),
    ("without_retrospective_pair", ("retrospective_endpoint",)),
    ("without_retrospective_or_holiday_pairs", ("retrospective_endpoint", "holiday_statistical_label")),
)


@dataclass(frozen=True)
class Snapshot:
    day: date
    published: date
    quality: str
    alternate_reading: bool
    levels: dict
    printed_changes: dict

    @property
    def closes(self):
        return sum(self.levels[key] for key in OWNERS) == self.levels["total"]


def parse(table):
    by_day = defaultdict(list)
    for row in table:
        day = date.fromisoformat(row["date"])
        require(day.weekday() == 3 and row["unit"] == "t", "Expected Thursday labels and physical tonnes")
        by_day[day].append(row)
    result = []
    for day, group in sorted(by_day.items()):
        records = {r["metric"].removeprefix(PREFIX): r for r in group if r["metric"].startswith(PREFIX)}
        require(len(group) == len(records) == len(FIELDS) and set(records) == set(FIELDS),
                "The five SMM fields must appear once for each label")
        provenance = {(r["published"], r["quality"], r["source"], r["url"], r["note"]) for r in group}
        require(len(provenance) == 1, "Mixed provenance inside a Thursday snapshot")
        stamp, quality, _, _, note = provenance.pop()
        published = date.fromisoformat(stamp)
        require(day <= published and quality in ("secondary_report", "secondary_retrospective"),
                "Invalid dated secondary source")
        levels = {key: int(r["value"]) for key, r in records.items()}
        printed = {key: int(r["reported_weekly_change_t"]) if r["reported_weekly_change_t"] else None
                   for key, r in records.items()}
        require(min(levels.values()) >= 0, "Negative physical stock")
        result.append(Snapshot(day, published, quality, "剔除" in note, levels, printed))
    return result


def verified_input(archive):
    receipt = supplement.verify()
    source = archive / INPUT
    expected = receipt["input_sha256_lf"][INPUT]
    require(supplement.sha(source) == expected, "The signed SMM source fingerprint does not match")
    table = supplement.read(source)
    index = [row for row in supplement.read(supplement.INDEX) if row["series"] == "smm"]
    filing = [(r["date"], r["metric"], r["source"], r["published"], r["quality"], r["url"]) for r in table]
    catalog = [(r["period"], r["field"], r["source"], r["published"], r["status"], r["url"]) for r in index]
    require(sorted(filing) == sorted(catalog), "SMM source metadata differs from the signed index")
    require(len(table) == receipt["rows"]["smm"], "SMM receipt row count")
    return parse(table), expected


def sign(delta, rounding_width):
    if abs(delta) <= rounding_width:
        return 0
    return 1 if delta > 0 else -1


def comparison(total, component):
    if not total or not component:
        return "unresolved"
    return "opposite" if total != component else "same"


def week_pair(previous, current):
    flags = []
    if any(s.quality == "secondary_retrospective" for s in (previous, current)):
        flags.append("retrospective_endpoint")
    if HOLIDAY_LABEL in (previous.day, current.day):
        flags.append("holiday_statistical_label")
    if previous.alternate_reading or current.alternate_reading:
        flags.append("accepted_alternate_report_reading")
    row = {
        "previous_label": previous.day.isoformat(),
        "current_label": current.day.isoformat(),
        "previous_report_day": previous.published.isoformat(),
        "current_report_day": current.published.isoformat(),
        "elapsed_days": (current.day - previous.day).days,
        "flags": flags,
    }
    if current.day - previous.day != WEEK:
        return dict(row, status="weekly_label_gap")
    if not (previous.closes and current.closes):
        return dict(row, status="unreconciled_snapshot")
    delta = {key: current.levels[key] - previous.levels[key] for key in FIELDS}
    require(sum(delta[key] for key in OWNERS) == delta["total"], "Weekly stock contributions do not close")
    marks = {key: sign(change, 1) for key, change in delta.items()}
    # A retained sum directly combines three rounded sector levels at each end.
    without = {key: sum(delta[other] for other in OWNERS if other != key) for key in OWNERS}
    printed = {
        key: ("missing" if value is None else "exact" if value == delta[key] else "conflict")
        for key, value in current.printed_changes.items()
    }
    return dict(row, status="comparable", delta_t=delta, guarded_sign=marks,
                printed_delta_check=printed,
                category_vs_total={key: comparison(marks["total"], marks[key]) for key in OWNERS},
                remaining_vs_total={
                    key: comparison(marks["total"], sign(value, len(OWNERS) - 1)) for key, value in without.items()
                })


def aggregate(pairs, exclude):
    selected = [row for row in pairs if row["status"] == "comparable" and not set(exclude).intersection(row["flags"])]
    results = {}
    for contrast in ("category_vs_total", "remaining_vs_total"):
        table = {key: Counter(row[contrast][key] for row in selected) for key in OWNERS}
        results[contrast] = {
            "per_category": {key: {status: tally[status] for status in ("same", "opposite", "unresolved")}
                             for key, tally in table.items()},
            "weeks_with_any_opposite": sum("opposite" in row[contrast].values() for row in selected),
        }
    signs = {key: Counter(row["guarded_sign"][key] for row in selected) for key in FIELDS}
    printed = Counter(value for row in selected for value in row["printed_delta_check"].values())
    return {
        "comparable_weeks": len(selected),
        "directions": {key: {"up": tally[1], "down": tally[-1], "unresolved": tally[0]} for key, tally in signs.items()},
        "reported_changes": {key: printed[key] for key in ("exact", "conflict", "missing")},
        **results,
    }


def analyze(snapshots):
    require(bool(snapshots), "At least one SMM stock snapshot is required")
    pairs = [week_pair(previous, current) for previous, current in zip(snapshots, snapshots[1:])]
    consecutive = Counter(row["status"] for row in pairs)
    first = snapshots[0].day
    lead_gap = max(0, (first - RETRACE_FROM).days // 7)
    return {
        "snapshots": len(snapshots),
        "level_sums_exact_at_display": sum(s.closes for s in snapshots),
        "first_label": first.isoformat(),
        "last_label": snapshots[-1].day.isoformat(),
        "weekly_labels_before_archive_not_observed_here": lead_gap,
        "earlier_unobserved_labels": (
            {"first": RETRACE_FROM.isoformat(), "last": (first - WEEK).isoformat()} if lead_gap else None
        ),
        "retrospective_snapshots": sum(s.quality == "secondary_retrospective" for s in snapshots),
        "alternate_report_reading_snapshots": sum(s.alternate_reading for s in snapshots),
        "holiday_labeled_snapshots": sum(s.day == HOLIDAY_LABEL for s in snapshots),
        "pairs": {name: consecutive[name] for name in ("comparable", "weekly_label_gap", "unreconciled_snapshot")},
        "selections": {name: aggregate(pairs, exclude) for name, exclude in WINDOWS},
    }, pairs


def run(archive, dest=DEST):
    out = dest.resolve()
    require(out.is_relative_to(DEST.resolve()), "SMM output must stay in the ignored private directory")
    require(not archive.resolve().is_relative_to(ROOT), "Use the authorized supplement archive")
    snapshots, expected = verified_input(archive)
    result, detail = analyze(snapshots)
    audit = {
        "source": SOURCE_NOTES,
        "input_sha256_lf": expected,
        "sha256_lf": fingerprints([Path(__file__).resolve(), Path(supplement.__file__).resolve()]),
        "rules": {
            "weekly_label": "Use reported Thursday labels and exact seven-day differences. Do not interpolate or treat the holiday label as a month-end measurement.",
            "source": "Secondary reports, with the first available measurement explicitly retrospective. Report dates are printed dates, with no verified original collection or first release time.",
            "ownership": "Market estimates by sector with holding rights: upstream, cathode, trading, and cells including an other bucket. Preserve this last combined category. No plant-level ownership, customer processing, payment status, or availability for separate sale is identified.",
            "change_check": "Compare each cited report's printed weekly change against independent subtraction at the displayed integer-tonne precision.",
            "directions": "Use half the displayed unit per endpoint. An overlapping or touching interval has unresolved direction. Compare each sector with the entire market sum, and separately compare the remaining three sectors with that sum.",
            "denominators": "Keep every comparable pair in the stated window, including unresolved directions. Any-opposite counts refer to unique weekly pairs, not the sum across sectors.",
        },
        "results": result,
    }
    audit_path = out / "audit.json"
    detail_path = out / "weeks.json"
    if audit_path.exists():
        require(read(detail_path) == detail and read(audit_path) == dict(audit, weeks_sha256=digest(detail_path)),
                "Existing SMM output does not match the replay")
    else:
        require(not detail_path.exists(), "SMM private output path already exists")
        write_json(detail_path, detail)
        write_json(audit_path, dict(audit, weeks_sha256=digest(detail_path)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--dest", type=Path, default=DEST)
    args = parser.parse_args()
    print(json.dumps(run(args.archive, args.dest), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
