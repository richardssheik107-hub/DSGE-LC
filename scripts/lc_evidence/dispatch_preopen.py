"""Count licensed survey windows strictly before the target production month."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
import json
from pathlib import Path

from . import delivery_clock
from .record import ROOT, mapped, months, read, require, rows, write_json


VINTAGES = ("20261226", "20261227")
TARGETS = tuple(date.fromisoformat(month + "-01") for month in months("2026-07", "2026-12"))
TIERS = ("archived_body", "all_verified_bodies", "verified_first_visibility")
OUTPUT = ROOT / "local/dispatch_20261227/preopen/audit.json"
WEEK = timedelta(days=7)
SERIES = {
    "trader": ("贸易商锂矿周库存", ("现货万吨", "可售万吨")),
    "port": ("港口锂矿周库存", ("国内港口实物万吨",)),
    "shipping": ("澳矿发运至中国", ("发运万吨",)),
    "cost": ("分工艺即期成本利润", ("成本元每吨",)),
}


@dataclass(frozen=True)
class Observation:
    start: date
    end: date
    safe_day: date
    verified_day: date | None
    screened: bool
    archived_body: bool
    sample: str = ""


@dataclass(frozen=True)
class Window:
    status: str
    endpoints: tuple[date, ...] = ()


def prior_month(cutoff):
    return (cutoff - timedelta(days=1)).replace(day=1)


def latest_window(observations, cutoff, tier, kind):
    require(cutoff.day == 1, "Use the first day of the target month")
    require(tier in TIERS and kind in SERIES, "Unknown rule")
    first = prior_month(cutoff)
    period = [r for r in observations if first <= r.start <= r.end < cutoff]
    if not period:
        return Window("no_rows_in_prior_month")
    qualified = [r for r in period if r.screened and (tier != "archived_body" or r.archived_body)]
    if len(qualified) < 2:
        return Window("insufficient_qualified_prior_rows")
    released = [r for r in qualified if r.safe_day < cutoff]
    if len(released) < 2:
        return Window("insufficient_released_before_open")
    if tier == "verified_first_visibility":
        released = [r for r in released if r.verified_day is not None and r.verified_day < cutoff]
        if len(released) < 2:
            return Window("first_visibility_not_verified_before_open")
    previous, latest = sorted(released, key=lambda r: r.end)[-2:]
    endpoints = (previous.end, latest.end)
    if kind == "shipping":
        if any(r.end - r.start + timedelta(days=1) != WEEK for r in (previous, latest)):
            return Window("non_seven_day_shipping_period", endpoints)
        if previous.end + timedelta(days=1) != latest.start:
            return Window("latest_shipping_periods_not_contiguous", endpoints)
    elif latest.end - previous.end != WEEK:
        return Window("latest_two_dates_not_seven_days_apart", endpoints)
    if kind == "trader" and (not previous.sample or previous.sample != latest.sample):
        return Window("trader_sample_size_differs_or_missing", endpoints)
    return Window("eligible", endpoints)


def observation(row, clock, kind, required_fields):
    start = date.fromisoformat(row["起始日" if kind == "shipping" else "统计日"])
    end = date.fromisoformat(row.get("终止日") or start.isoformat())
    expected_end = end.isoformat() if kind == "shipping" else ""
    require(clock["period"] == start.isoformat() and clock["end"] == expected_end
            and clock["shown"] == row["发布时点"] and clock["evidence"] == row["证据"],
            "Survey and clock identity disagree")
    require(clock["screened"] in ("0", "1") and clock["first_seen_verified"] in ("0", "1"),
            "Invalid evidence flag")
    safe_day = date.fromisoformat(clock["safe_day"])
    capture = date.fromisoformat(clock["capture"][:10])
    require(start <= end <= safe_day <= capture, "Inconsistent survey or capture dates")
    if kind == "shipping":
        require(int(row["天数"]) == (end - start).days + 1, "Shipping duration mismatch")
        regular = end - start + timedelta(days=1) == WEEK
    else:
        regular = True
    return Observation(
        start, end, safe_day, capture if clock["first_seen_verified"] == "1" else None,
        clock["screened"] == "1" and regular and all(row[field].strip() for field in required_fields),
        row["证据"] == "网页正文", row.get("样本家数", ""),
    )


def cost_pairs(routes):
    paired = []
    for day, records in sorted(routes.items()):
        if len(records) != 2:
            continue
        sides = tuple(records.values())
        verified = [r.verified_day for r in sides if r.verified_day is not None]
        paired.append(Observation(
            day, day, max(r.safe_day for r in sides), max(verified) if len(verified) == 2 else None,
            all(r.screened for r in sides), all(r.archived_body for r in sides),
        ))
    return paired


def load_archive(study, vintage, family):
    folder = study / f"数据归档_{vintage}" / f"归档{family}"
    audit = read(folder / "audit.json")
    require(audit["version"].split(".")[0] == vintage, "Archive vintage mismatch")
    files = audit["files"]
    if vintage == "20261226":
        clocks = delivery_clock.inputs(study, family)
    else:
        clocks = mapped(rows(folder / "clocks.csv", files["clocks.csv"]), "source")
    result = {}
    identities = {}
    for kind, (topic, fields) in SERIES.items():
        name = f"10_surveys/{topic}.csv"
        data = mapped(rows(folder / name, files[name]), "来源")
        observations = []
        routes = defaultdict(dict)
        identities[kind] = sorted(data)
        for source, row in data.items():
            clock = clocks[source]
            require(clock["topic"] == topic, "Survey topic mismatch")
            item = observation(row, clock, kind, fields)
            if kind == "cost":
                route = row["工艺"]
                require(route in ("锂辉石", "锂云母") and route not in routes[item.end],
                        "Repeated or unknown cost route")
                routes[item.end][route] = item
            else:
                observations.append(item)
        if kind == "cost":
            observations = cost_pairs(routes)
        observations.sort(key=lambda r: r.end)
        require(len({r.end for r in observations}) == len(observations), "Repeated observation end date")
        result[kind] = observations
    return result, identities


def outcomes(source, targets):
    return {
        tier: {
            kind: [latest_window(series, month, tier, kind) for month in targets]
            for kind, series in source.items()
        }
        for tier in TIERS
    }


def shared_stock(port, trader):
    if port.status != "eligible" or trader.status != "eligible":
        return "one_or_both_not_eligible"
    return "eligible" if port.endpoints == trader.endpoints else "different_date_pairs"


def aggregate(result):
    return {
        tier: {
            **{name: dict(Counter(window.status for window in windows))
               for name, windows in groups.items()},
            "shared_port_and_trader": dict(Counter(
                shared_stock(p, t) for p, t in zip(groups["port"], groups["trader"], strict=True)
            )),
        }
        for tier, groups in result.items()
    }


def cost_transition(before, after):
    if (before.status == "eligible" and after.status == "latest_two_dates_not_seven_days_apart"
            and before.endpoints[-1] < after.endpoints[-1]):
        return "lost_adjacent_window_after_newer_pair_qualified"
    return f"{before.status}_to_{after.status}"


def run(study):
    studies = {
        vintage: {family: load_archive(study, vintage, family) for family in ("A", "B")}
        for vintage in VINTAGES
    }
    for families in studies.values():
        require(families["A"] == families["B"], "Archive A and B disagree")
    before, old_identity = studies[VINTAGES[0]]["A"]
    after, new_identity = studies[VINTAGES[1]]["A"]
    require(old_identity == new_identity, "Article universe changed")
    for kind in SERIES:
        previous_keys = [(r.start, r.end, r.safe_day, r.verified_day, r.sample) for r in before[kind]]
        updated_keys = [(r.start, r.end, r.safe_day, r.verified_day, r.sample) for r in after[kind]]
        require(previous_keys == updated_keys, "Survey dates, clocks or sample counts changed")
    old = outcomes(before, TARGETS)
    new = outcomes(after, TARGETS)
    transitions = {
        tier: dict(Counter(
            cost_transition(a, b)
            for a, b in zip(old[tier]["cost"], new[tier]["cost"], strict=True)
        ))
        for tier in TIERS
    }
    return {
        "target_count": len(TARGETS),
        "rules": {
            "window": "Both observations inside the previous calendar month. Conservative release day strictly before the first day of the target month.",
            "selection": "Use the latest two qualifying observations. Never search earlier for an adjacent pair after those two have been selected.",
            "comparison": "Stock and paired cost observations exactly seven days apart. Trader sample size unchanged. Shipping intervals each seven days, adjacent and nonoverlapping.",
            "pairing": "Costs paired by shared statistics date and screened on both routes. Joint trader and port count requires both endpoints to match.",
            "visibility": "Archived page-body and login-verified body are distinct tiers. Historical first visibility needs an explicit verification flag and a pre-opening capture.",
            "scope": "Coverage only. No cost magnitude, signed inventory change, supply lag, production outcome or causal claim.",
        },
        "vintage": {VINTAGES[0]: aggregate(old), VINTAGES[1]: aggregate(new)},
        "cost_coverage_transitions": transitions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    result = run(parser.parse_args().study)
    if OUTPUT.exists():
        require(read(OUTPUT) == result, "Private output already exists and differs")
    else:
        write_json(OUTPUT, result)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
