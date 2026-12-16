"""Read-only verification of LC event-level collateral records. Never extend events into a daily path."""

import argparse
import csv
import re
from datetime import date
from decimal import Decimal
from pathlib import Path

from mofcom_inputs import ROOT, digest, ensure, read

F = "lc_phase1_margin_events_20261216.json"
REG = ROOT / "references" / F
AUDIT = ROOT / "docs/validation" / F


def validate():
    src = read(REG)
    d = read(AUDIT)
    ensure(
        len(src) == len({a["id"] for a in src}) == d["archives"] == 15
        and digest(REG, True) == d["sha256"]["来源清单.json"],
        "registry",
    )
    for r in src:
        ensure(
            r["url"].startswith("https://")
            and re.fullmatch("[a-f0-9]{64}", r["sha256"])
            and r["filename"] == Path(r["filename"]).name,
            r["id"],
        )
    ensure(
        d["exchange_notices"] == 9
        and len(d["explicit_dates"]) == 8
        and d["conditional_restart_realizations_verified"] == 0,
        "event times",
    )
    ensure(
        not any(d[k] for k in ["direct_exchange_download", "daily_series_created", "full_timeline"]), "scope"
    )
    return src, d


def load(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def markup(r, k):
    actual = r["broker_" + k + "_pct"]
    premium = r[k + "_markup_pp"]
    if not actual:
        ensure(not premium, "missing rate")
        return
    ensure(
        Decimal(actual) - Decimal(r["exchange_" + k + "_pct"]) == Decimal(premium) >= 0, "margin difference"
    )


def verify(home):
    src, d = validate()
    for item in src:
        p = home / "原件" / item["filename"]
        ensure(p.stat().st_size == item["bytes"] and digest(p) == item["sha256"], p.name)
    for file, sha in d["sha256"].items():
        ensure(digest(home / file) == sha, file)
    ensure(digest(home / "check_margins.py") == d["script_sha256"], "local extraction script")
    events = load(home / "交易所事件.csv")
    clients = load(home / "公司客户标准.csv")
    ids = {a["id"] for a in src}
    indexed = {}
    for r in events:
        start = r["settlement_effective"]
        ensure(
            r["source"] in ids
            and not r["actual_restart_settlement"]
            and r["higher_standard_prevails"] == "True",
            "unsupported start",
        )
        ensure(
            (start and date.fromisoformat(start) >= date.fromisoformat(r["issued"]))
            or (not start and r["reopen_reference_only"]),
            "order",
        )
        key = (r["notice"], r["scope"], start)
        ensure(key not in indexed, "scope")
        indexed[key] = r
    ensure(
        len(events) == d["exchange_rows"] and len({r["notice"] for r in events}) == d["exchange_notices"],
        "notices",
    )
    ensure(
        sorted({r["settlement_effective"] for r in events if r["settlement_effective"]})
        == d["explicit_dates"],
        "dates",
    )
    ensure(
        sum(bool(r["reopen_reference_only"]) for r in events) == d["conditional_restart_references"],
        "conditions",
    )
    for r in clients:
        e = indexed[r["notice"], r["scope"], r["settlement_effective"]]
        ensure(r["source"] in ids, "broker source")
        for k in ["spec", "hedge"]:
            field = "exchange_" + k + "_pct"
            ensure(r[field] == e[field], "rule")
            markup(r, k)
    ensure(
        len(clients) == d["broker_rows"] and len({r["broker"] for r in clients}) == d["brokers"], "brokers"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path)
    a = parser.parse_args()
    validate()
    if a.home:
        verify(a.home)
    print("LC margin notices verified, raw hashes and matched tables:", bool(a.home))
