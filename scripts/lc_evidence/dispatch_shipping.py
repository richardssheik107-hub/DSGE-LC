"""Compare fixed shipping leads and future placebos on identical stock weeks."""
import argparse
from collections import Counter
from datetime import timedelta
from fractions import Fraction
import json
from pathlib import Path

from . import dispatch_ore_clock as ore
from .record import ROOT, digest, fingerprints, read, require, write_json


DEST = ROOT / "local/dispatch_20261227/shipping"
LAGS = (2, 4)
SUPPORTS = {
    "both_horizons": tuple(offset for lag in LAGS for offset in (-lag, lag)),
    **{f"lag_{lag}_weeks": (-lag, lag) for lag in LAGS},
}
METRICS = ("port_stock", "trader_saleable_share")
PROTOCOL = {
    "vintages": ["20261226.1", "20261227.1"],
    "stock_window": "Port and trader weekly changes must have identical start and end dates. Require unchanged count of sampled traders.",
    "shipping_window": "Both original shipment periods are adjacent, nonoverlapping and exactly seven days. Match the change end to the Sunday of the stock end date minus or plus the registered number of weeks.",
    "lead_weeks": list(LAGS),
    "future_placebo_weeks": list(LAGS),
    "calendar_order": "The second leading shipment period must end before the first stock statistics date. The first future shipment period must begin after the last stock statistics date.",
    "clock_guard": "The later conservative disclosure of the two leading shipment reports must be strictly before the first stock statistics date. Both stock changes must be conservatively disclosed strictly before the first future shipment period begins, and both future shipment reports must be disclosed strictly after the last stock statistics date. Equality on the same day is excluded.",
    "common_support": "Primary: both endpoints, both stock metrics, all four shipment offsets, and the full conservative clock guard on each week. Secondary: same requirements within each symmetric two-arm horizon. Calendar-only results use the same matching without imposing disclosure.",
    "precision": "Bound each displayed absolute level by half of its last displayed unit. Bound trader saleable share by dividing opposite bounds for saleable and total spot tonnage, capped at one. Intersecting or touching intervals do not resolve a direction.",
    "counts": "Keep unresolved directions in each denominator. Assign no sign results when matched support is empty. No interpolation, no timing search, no estimate of transit duration or causal effect.",
    "visibility": "Conservative dates from archived reports support replay. Historical first visibility of the presently verified article is not established.",
}


def ratio_interval(total, saleable):
    lower, upper = map(Fraction, ore.feed.interval(total))
    sale_lower, sale_upper = map(Fraction, ore.feed.interval(saleable))
    require(0 <= saleable <= total, "Saleable ore must be a subset of trader spot tonnage")
    if lower <= 0:
        return None
    return sale_lower / upper, min(Fraction(1), sale_upper / lower)


def share_change(trader):
    before = ratio_interval(*trader.left.level)
    after = ratio_interval(*trader.right.level)
    return ore.feed.trend(before, after) if before is not None and after is not None else 0


def same_stock_weeks(port, trader):
    return {
        day: (port[day], trader[day])
        for day in sorted(port.keys() & trader.keys())
        if port[day].left.end == trader[day].left.end
    }


def period_order(stocks, shipments):
    port, _ = stocks
    return all(
        source.right.end < port.left.end if offset < 0 else source.left.start > port.right.end
        for offset, source in shipments.items()
    )


def disclosure_order(stocks, shipments):
    port, trader = stocks
    stock_disclosures = [change.announced(True) for change in (port, trader)]
    if None in stock_disclosures:
        return False
    latest_stocks = max(stock_disclosures)
    for offset, change in shipments.items():
        if offset < 0:
            published = change.announced(True)
            if published is None or published >= port.left.end:
                return False
        elif (latest_stocks >= change.left.start or change.left.safe is None or change.right.safe is None
              or min(change.left.safe, change.right.safe) <= port.right.end):
            return False
    return True


def matched_weeks(stocks, shipping, offsets):
    counts = Counter()
    calendar, clock_guarded = [], []
    absent_by_offset = Counter()
    for week, pair in stocks.items():
        sunday = ore.week_ending(week)
        ships = {offset: shipping.get(sunday + offset * ore.WEEK) for offset in offsets}
        for offset, source in ships.items():
            if source is None:
                absent_by_offset[offset] += 1
        if None in ships.values():
            counts["missing_at_least_one_shipment_change"] += 1
            continue
        if not period_order(pair, ships):
            counts["wrong_statistical_order"] += 1
            continue
        calendar.append((pair, ships))
        if disclosure_order(pair, ships):
            clock_guarded.append((pair, ships))
        else:
            counts["failed_conservative_disclosure"] += 1
    return calendar, clock_guarded, {
        "common_stock_weeks": len(stocks),
        "missing_at_least_one_shipment_change": counts["missing_at_least_one_shipment_change"],
        "wrong_statistical_order": counts["wrong_statistical_order"],
        "calendar_only_support": len(calendar),
        "failed_conservative_disclosure": counts["failed_conservative_disclosure"],
        "clock_guarded_support": len(clock_guarded),
        "missing_ship_by_arm": {arm(offset): absent_by_offset[offset] for offset in offsets},
    }


def arm(offset):
    return f"{'lead' if offset < 0 else 'future'}_{abs(offset)}w"


def sign_counts(weeks, offsets):
    if not weeks:
        return {"weeks": 0, "status": "no_common_support", "arms": None}
    counts = {offset: {metric: Counter() for metric in METRICS} for offset in offsets}
    for (port, trader), ships in weeks:
        scores = (port.total, share_change(trader))
        for offset, ship in ships.items():
            for metric, direction in zip(METRICS, scores, strict=True):
                tally = counts[offset][metric]
                tally[ore.outcome(ship.total, direction)] += 1
                if ship.total == 0 and direction == 0:
                    tally["both_unresolved"] += 1
                elif ship.total == 0:
                    tally["shipping_only_unresolved"] += 1
                elif direction == 0:
                    tally["outcome_only_unresolved"] += 1
    breakdown = ("same", "opposite", "unresolved", "shipping_only_unresolved",
                 "outcome_only_unresolved", "both_unresolved")
    return {
        "weeks": len(weeks),
        "status": "compared",
        "arms": {
            arm(offset): {metric: {key: tally[key] for key in breakdown}
                          for metric, tally in counts[offset].items()}
            for offset in offsets
        },
    }


def summarize(ledger):
    changes = {kind: ore.adjacent(kind, observations) for kind, observations in ledger.items()}
    shared = same_stock_weeks(changes["port"], changes["trader"])
    output = {}
    for name, offsets in SUPPORTS.items():
        calendar, guarded, flow = matched_weeks(shared, changes["ship"], offsets)
        output[name] = {
            "support": flow,
            "conservative_disclosure": sign_counts(guarded, offsets),
            "calendar_only": sign_counts(calendar, offsets),
        }
    return {
        "adjacent_changes": {kind: len(table) for kind, table in changes.items()},
        "comparisons": output,
    }


def protocol_file(dest):
    path = dest.resolve()
    require(path.is_relative_to(DEST.resolve()), "Output must be under the private shipping directory")
    return path / "protocol.json"


def register(dest):
    path = protocol_file(dest)
    if not path.exists():
        write_json(path, PROTOCOL)
    require(read(path) == PROTOCOL, "Registered protocol differs from the implementation")
    return path


def run(study, dest=DEST):
    path = protocol_file(dest)
    require(path.is_file() and read(path) == PROTOCOL, "Register the fixed protocol before running")
    require(not study.resolve().is_relative_to(ROOT), "Use authorized private survey inputs")
    a, b = (ore.vintage_inputs(study, edition) for edition in "AB")
    require(a == b, "Signed survey editions disagree")
    independent = [{key: summarize(ledger) for key, ledger in entry[0].items()} for entry in (a, b)]
    require(independent[0] == independent[1], "Independent edition results disagree")
    audit = {
        "protocol": PROTOCOL,
        "protocol_sha256": digest(path),
        "archive_editions": ["A", "B"],
        "upgrades": a[1],
        "results": independent[0],
        "source_hashes": a[2],
        "sha256_lf": fingerprints([Path(__file__).resolve(), Path(ore.__file__).resolve()]),
    }
    target = path.with_name("audit.json")
    if target.exists():
        require(read(target) == audit, "Existing shipping output differs")
    else:
        write_json(target, audit)
    return {"upgrades": audit["upgrades"], "results": audit["results"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path)
    parser.add_argument("--dest", type=Path, default=DEST)
    parser.add_argument("--register", action="store_true")
    options = parser.parse_args()
    if options.register:
        register(options.dest)
        print("Shipping comparison protocol registered.")
    else:
        if options.study is None:
            parser.error("--study is required for the licensed archive replay")
        print(json.dumps(run(options.study, options.dest), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
