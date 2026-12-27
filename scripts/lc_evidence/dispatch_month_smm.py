"""Compare the first calendar Thursday with other matched SMM stock weeks."""

import argparse
from collections import Counter
from datetime import date, timedelta
import json
from pathlib import Path

from . import dispatch_smm_title as smm
from .record import ROOT, digest, fingerprints, months, read, require, write_json


DEST = ROOT / "local/dispatch_20261227/month_smm"
TARGETS = tuple(date.fromisoformat(month + "-01") for month in months("2026-05", "2026-12"))
WINDOWS = smm.WINDOWS
PATTERNS = ("upstream_down_cathode_up", "upstream_up_cathode_down", "other")
PROTOCOL = {
    "source": "Signed 03_smm only. First whole calendar month after the advertised April 30 retrospective boundary through December 2026.",
    "months": [month.isoformat()[:7] for month in TARGETS],
    "anchor": "First calendar Thursday of every target month. Missing snapshots or neighboring weeks never shift the anchor.",
    "comparison": "Upstream change from the preceding Thursday through the anchor against cathode change over the same interval, and against cathode change from the anchor to the next Thursday.",
    "support": "The previous, anchor and next labels must all exist exactly seven days apart with reconciled SMM snapshots. Apply exclusions to all three. Retain only months with an eligible first Thursday and at least one eligible other Thursday when comparing group frequencies. Pool eligible other Thursdays within those same months.",
    "exclusions": "Show all labels, then omit any retrospective endpoint, then additionally omit any pair that touches the October 1 statistical label. Alternate report readings remain flagged.",
    "rounding": "Use the direction guarded by half of the displayed tonne unit at each endpoint. Keep unresolved signs within other and count them separately.",
    "temporal_scope": "Post hoc inventory snapshots using fixed calendar labels. The statistic neither establishes the original collection time nor reallocates inventory between named plants or identifies shipments, orders or customer consumption.",
}


def first_thursday(month):
    require(month.day == 1, "Expected the first calendar day")
    return month + timedelta(days=(3 - month.weekday()) % 7)


def calendar_thursdays(month):
    first = first_thursday(month)
    return [day for offset in range(5) if (day := first + offset * smm.WEEK).month == month.month]


def pattern(upstream, cathode):
    if upstream < 0 < cathode:
        return PATTERNS[0]
    if cathode < 0 < upstream:
        return PATTERNS[1]
    return PATTERNS[2]


def anchor(day, month, snapshots):
    row = {
        "month": month.isoformat()[:7],
        "anchor": day.isoformat(),
        "first_thursday": day == first_thursday(month),
        "snapshot_available": day in snapshots,
        "same_week_available": False,
        "same_flags": [],
        "flags": [],
    }
    if day not in snapshots:
        return dict(row, support="missing_anchor_snapshot")
    current = snapshots[day]
    previous = snapshots.get(day - smm.WEEK)
    adjacent = snapshots.get(day + smm.WEEK)
    if current.quality == "secondary_retrospective":
        row["flags"].append("retrospective_endpoint")
    if day == smm.HOLIDAY_LABEL:
        row["flags"].append("holiday_statistical_label")
    if current.alternate_reading:
        row["flags"].append("accepted_alternate_report_reading")
    if previous is None:
        return dict(row, support="missing_previous_thursday")
    same = smm.week_pair(previous, current)
    row["same_flags"] = same["flags"]
    row["flags"] = same["flags"]
    if same["status"] != "comparable":
        return dict(row, support="unreconciled_same_week")
    row["same_week_available"] = True
    if adjacent is None:
        return dict(row, support="missing_next_thursday")
    later = smm.week_pair(current, adjacent)
    row["flags"] = sorted(set(same["flags"]) | set(later["flags"]))
    if later["status"] != "comparable":
        return dict(row, support="unreconciled_next_week")
    u = same["guarded_sign"]["upstream"]
    ca = same["guarded_sign"]["cathode"]
    cb = later["guarded_sign"]["cathode"]
    return dict(row, support="eligible", same_week=pattern(u, ca), next_week=pattern(u, cb),
                same_week_unresolved=0 in (u, ca), next_week_unresolved=0 in (u, cb))


def support_status(row, excluded):
    if row["support"] != "eligible":
        return row["support"]
    return next((f"excluded_{flag}" for flag in excluded if flag in row["flags"]), "eligible")


def group_counts(group):
    result = {}
    for timing in ("same_week", "next_week"):
        counter = Counter(row[timing] for row in group)
        result[timing] = {
            **{status: counter[status] for status in PATTERNS},
            "unresolved_within_other": sum(row[timing + "_unresolved"] for row in group),
        }
    return {"weeks": len(group), **result}


def summarize(anchors, excluded):
    first = [row for row in anchors if row["first_thursday"]]
    other = [row for row in anchors if not row["first_thursday"]]
    first_status = Counter(support_status(row, excluded) for row in first)
    other_status = Counter(support_status(row, excluded) for row in other)
    eligible_first = [row for row in first if support_status(row, excluded) == "eligible"]
    eligible_other = [row for row in other if support_status(row, excluded) == "eligible"]
    matched = {row["month"] for row in eligible_first} & {row["month"] for row in eligible_other}
    return {
        "target_months": len(first),
        "first_snapshot_present": sum(row["snapshot_available"] for row in first),
        "first_consecutive_same_week": sum(row["same_week_available"] for row in first),
        "first_same_week_after_exclusions": sum(
            row["same_week_available"] and set(excluded).isdisjoint(row["same_flags"]) for row in first
        ),
        "first_paired_support": dict(first_status),
        "other_calendar_thursdays": len(other),
        "other_paired_support": dict(other_status),
        "matched_months": len(matched),
        "status": "compared" if matched else "no_common_support",
        "first_thursday": group_counts([row for row in eligible_first if row["month"] in matched]),
        "other_thursdays": group_counts([row for row in eligible_other if row["month"] in matched]),
    }


def analyze(snapshots, targets=TARGETS):
    by_day = {stamp.day: stamp for stamp in snapshots}
    require(len(by_day) == len(snapshots), "Duplicate Thursday snapshot")
    require(all(stamp.weekday() == 3 for stamp in by_day), "Only Thursday snapshots")
    details = [anchor(day, month, by_day) for month in targets for day in calendar_thursdays(month)]
    return {name: summarize(details, excluded) for name, excluded in WINDOWS}, details


def protocol_file(dest):
    path = dest.resolve()
    require(path.is_relative_to(DEST.resolve()), "Output must stay in the private month-SMM directory")
    return path / "protocol.json"


def register(dest):
    path = protocol_file(dest)
    if not path.exists():
        write_json(path, PROTOCOL)
    require(read(path) == PROTOCOL, "Protocol differs from the registered definition")
    return path


def run(archive, dest=DEST):
    settings = protocol_file(dest)
    require(settings.is_file() and read(settings) == PROTOCOL, "Register timing before replay")
    require(not archive.resolve().is_relative_to(ROOT), "Use the authorized supplement archive")
    snapshots, source_sha = smm.verified_input(archive)
    summary, details = analyze(snapshots)
    detail_path = settings.with_name("weeks.json")
    report_path = settings.with_name("audit.json")
    audit = {
        "input_sha256_lf": source_sha,
        "protocol_sha256": digest(settings),
        "sha256_lf": fingerprints([Path(__file__).resolve(), Path(smm.__file__).resolve(),
                                   Path(smm.supplement.__file__).resolve()]),
        "approved_source": smm.SOURCE_NOTES,
        "results": summary,
    }
    if report_path.exists():
        require(read(detail_path) == details
                and read(report_path) == dict(audit, weeks_sha256=digest(detail_path)),
                "Existing private month-SMM report differs")
    else:
        require(not detail_path.exists(), "The private week report already exists")
        write_json(detail_path, details)
        write_json(report_path, dict(audit, weeks_sha256=digest(detail_path)))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--dest", type=Path, default=DEST)
    parser.add_argument("--register", action="store_true")
    args = parser.parse_args()
    if args.register:
        register(args.dest)
        print("Fixed monthly SMM protocol registered.")
    else:
        if args.archive is None:
            parser.error("--archive is required to replay the authorized SMM archive")
        print(json.dumps(run(args.archive, args.dest), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
