"""Reconcile dated underlying fields without equating option values to futures."""

import csv
import re
from collections import Counter, defaultdict
from datetime import date
from math import isfinite

from .record import HERE, digest, read, require

PLAN = read(HERE / "carry_scope.json")


def read_day(row):
    symbol = row["Symbol"]
    require(re.fullmatch(r"LC\d{4}-[CP]-\d+(?:\.\d+)?", symbol), "Not an LC option series")
    t = date.fromisoformat(row["TradingDate"]).isoformat()
    data = tuple(float(row[k]) for k in PLAN["fields"])
    require(all(isfinite(x) for x in data), "Invalid underlying")
    return (symbol[:6], t), data


def collect(lines):
    seen = set()
    panel = defaultdict(Counter)
    n = 0
    future = 0
    for r in lines:
        t = r["TradingDate"]
        # Only dates are needed to flag rows outside the agreed research sample.
        if date.fromisoformat(t).isoformat() > PLAN["last"]:
            future += 1
            continue
        k, data = read_day(r)
        tag = t, r["Symbol"]
        require(tag not in seen, "Duplicate option symbol-date")
        seen.add(tag)
        panel[k][data] += 1
        n += 1
    return panel, n, future


def reconcile(items, market, pairs):
    report = []
    differences = Counter()
    for k, group in sorted(items.items()):
        item = market.get(k)
        d = {
            "contract": k[0],
            "date": k[1],
            "repetitions": sum(group.values()),
            "versions": len(group),
            "in_futures": bool(item),
            "original_pair": k in pairs,
            "quote_flag": item["settlement_flag"] if item else "no_bar",
        }
        for i, (source, field) in enumerate(PLAN["fields"].items()):
            values = {e[i] for e in group}
            same = bool(item and item[field] and values == {float(item[field])})
            d[field + "_ok"] = same
            differences[field] += int(not same)
        d["all_match"] = all(d[f + "_ok"] for f in PLAN["fields"].values())
        report.append(d)
    return report, {
        "contracts": len({x[0] for x in items}),
        "days": len({x[1] for x in items}),
        "first": min(x[1] for x in items),
        "last": max(x[1] for x in items),
        "contract_days": len(report),
        "multiple_versions": sum(r["versions"] != 1 for r in report),
        "missing_futures": sum(not r["in_futures"] for r in report),
        "all_fields_identical": sum(r["all_match"] for r in report),
        "field_differences": dict(differences),
        "original_pairs_seen": sum(r["original_pair"] for r in report),
        "range_flags_repeated": sum(
            r["quote_flag"] == "outside_range" and r["settlement_price_ok"] for r in report
        ),
        "eligible_as_official_exchange_validation": False,
    }


def check(path, market, pairs):
    require(digest(path) == PLAN["options_sha256"], "LC file mismatch")
    with path.open(encoding="utf-8-sig", newline="") as f:
        items, used, future = collect(csv.DictReader(f))
    report, stats = reconcile(items, market, pairs)
    stats.update(file_rows=used + future, rows_through_cutoff=used, excluded_after_cutoff=future)
    return report, stats
