"""Rebuild fixed LC observation dates from the observed market calendar.

build(home) returns an aggregate receipt and 42 private rows. Set LC_CONTRACT_BARS
or pass bars=... to replay the archived five-minute tapes as a separate check.
Price levels, units, contract signs and the full exception list stay local.
"""
import os
from collections import Counter, defaultdict
from datetime import date, timedelta
from math import isfinite
from pathlib import Path

from .record import audit, close, digest, doc, mapped, measurement, months, read, require, rows

BAR_REGISTER = "7b0964b9264a0c2e91c0a9e962980a69f7c1bfb539f1f85bb984bbe19e6df6a7"
TENORS = ("10th", "30d")
CODES = ["LC" + m[2:].replace("-", "") for m in months("2024-01", "2025-09")]
FIELDS = ("open_price", "high_price", "low_price", "close_price", "volume")
asdate = date.fromisoformat


def keymap(table, *keys):
    result = {tuple(x[k] for k in keys): x for x in table}
    require(len(result) == len(table), "Duplicate contract key")
    return result


def calendar_pairs(dates):
    """Observed trading-day proxy. A 30d tie takes the earlier quote, like tenor.py."""
    dates = sorted(set(dates))
    grid = months("2023-12", "2025-09")
    tenth = {}
    for m in grid:
        days = [d for d in dates if d[:7] == m]
        require(len(days) >= 10, "Insufficient dates for expiry proxy")
        tenth[m] = days[9]
    for c, m, delivery in zip(CODES, grid, grid[1:]):
        end = tenth[delivery]
        target = asdate(end) - timedelta(days=30)
        nearby = [(abs((target - asdate(d)).days), d) for d in dates]
        gap, best = min(nearby)
        yield c, m, "10th", end, tenth[m]
        yield c, m, "30d", end, best if gap <= 3 else ""


def sign(delta):
    require(isfinite(delta), "Non-finite basis")
    return int(delta > 0) - int(delta < 0)


def aggregate(points):
    """Only positive-volume bars contribute to the reconstructed daily OHLCV."""
    active = [r for r in points if float(r["vol"]) > 0]
    require(active, "No traded five-minute bar")
    return dict(open_price=float(active[0]["open"]), high_price=max(float(r["high"]) for r in active),
                low_price=min(float(r["low"]) for r in active), close_price=float(active[-1]["close"]),
                volume=sum(float(r["vol"]) for r in active))


def intraday(folder, manifest, market, exceptions):
    """Check the whole 21-contract overlap, not just the selected quote dates."""
    require(digest(manifest) == BAR_REGISTER, "Changed local five-minute register")
    files = read(manifest)["bars"]
    require(set(files) == set(CODES), "Unexpected five-minute universe")
    seen, mismatches, fields, missing_ends = set(), set(), Counter(), []
    for c in CODES:
        info = files[c]
        tape = rows(Path(folder) / (c + ".csv"), info["sha256"])
        require(len(tape) == info["row_count"], "Five-minute row count")
        require(tape[-1]["date"][:10] == info["last_5min_date"], "Last bar date")
        expiry = info["rule_date"]
        require(expiry == info["last_tick_date"], "Archived tick end mismatch")
        if (c, expiry) not in market:
            missing_ends.append(c)
        grouped = defaultdict(list)
        last = ""
        for r in tape:
            require(r["StockID"].upper() == c and r["date"] > last and float(r["vol"]) >= 0,
                    "Unexpected five-minute contract, time order or volume")
            last = r["date"]
            if float(r["vol"]) > 0:
                grouped[last[:10]].append(r)
        for d, points in grouped.items():
            k = c, d
            require(k in market and market[k]["expiry_rule_proxy"] == expiry, "Daily universe mismatch")
            seen.add(k)
            stats = aggregate(points)
            diff = [tag for tag in FIELDS if stats[tag] != float(market[k][tag])]
            if diff:
                mismatches.add(k)
                fields.update(diff)
                if exceptions is not None:
                    exceptions.append(dict(contract=c, date=d, fields="|".join(diff),
                                           days=int(market[k]["calendar_days_left"]),
                                           settlement_flag=market[k]["settlement_flag"]))
    require(seen == {k for k in market if k[0] in files}, "Daily coverage mismatch")
    narrow = {k for k in seen if 25 <= int(market[k]["calendar_days_left"]) <= 35}
    return dict(
        checked=True, register_sha256=BAR_REGISTER, contracts=len(files), contract_days=len(seen),
        all_ohlcv_match=len(seen - mismatches), any_difference=len(mismatches),
        differences_by_field=dict(sorted(fields.items())), days_25_35=len(narrow),
        days_25_35_disagreements=len(narrow & mismatches),
        days_25_35_with_valid_settlement_disagreements=sum(
            market[k]["settlement_flag"] == "in_range" for k in narrow & mismatches
        ),
        missing_expiry_daily_bars=missing_ends,
        tick_end_source="Previously archived last tick dates. No tick or settlement replay.",
    ), mismatches


def compare_tenors(data):
    by_key = keymap(data, "contract", "method")
    common = [(by_key[c, "10th"], by_key[c, "30d"]) for c in CODES if (c, "30d") in by_key]
    out = dict(common_contracts=len(common), same_quote_date=sum(x["date"] == y["date"] for x, y in common))
    for field in ["close_basis", "settle_basis"]:
        pairs = [(sign(x[field]), sign(y[field])) for x, y in common]
        out[field] = dict(opposite=sum(a * b < 0 for a, b in pairs),
                          zero_vs_nonzero=sum((a == 0) != (b == 0) for a, b in pairs))
    return out


def summarize(rows_to_count):
    delays = [z["days_to_first_release"] for z in rows_to_count]
    tenors = [z["days"] for z in rows_to_count]
    return dict(n=len(rows_to_count), days_min=min(tenors), days_max=max(tenors),
                before_release=sum(z["before_release"] for z in rows_to_count),
                min_days_before_release=min(delays), max_days_before_release=max(delays),
                release_after_month_end=sum(z["release_after_month_end"] for z in rows_to_count),
                first_level_count=sum(z["first_level_available"] for z in rows_to_count),
                within_25_35=sum(z["in_band"] for z in rows_to_count),
                flips=sum(z["strict_basis_flip"] for z in rows_to_count),
                band_flips=sum(z["strict_basis_flip"] and z["in_band"] for z in rows_to_count))


def build(home: Path, *, bars=None, exceptions=None):
    """Optional exceptions list receives private five-minute vs daily mismatch keys."""
    home = Path(home)
    local = home.parent.parent / "本地复核"
    extra = read(doc("gfex_extra"))
    results = home / "实证准备_20261216"
    paths = {"carry": results / "02_库存期现限制", "clock": results / "23_信息时点与口径复核"}

    def source(k, name):
        if k == "extra":
            return rows(home / "补采_期货/数据表" / name, extra["local_sha256"][name])
        return rows(paths[k] / name, read(audit(k))["local_sha256"][name])

    original = keymap(rows(local / "逐行核对/逐合约对照_仅限本地.csv", extra["pairs_sha256"]), "code", "method")
    daily = mapped(measurement(home, "daily_local.csv", "计算结果"), "date")
    market = keymap(source("extra", "market.csv"), "contract", "trade_date")
    market_dates = {d for c, d in market}
    observed_spot = {t for t, r in daily.items() if min(market_dates) <= t <= max(market_dates) and r["P"]}
    require(observed_spot == market_dates, "Spot / daily calendar disagree")
    quotes = keymap(source("extra", "paired_prices.csv"), "contract", "method")
    fixed = keymap(source("carry", "固定日配对.csv"), "contract", "method")
    options = keymap(source("carry", "标的逐合约核验.csv"), "contract", "date")
    log = mapped(source("clock", "月度信息及口径.csv"), "month")
    notices = mapped(measurement(home, "月报版本核对.csv"), "month")
    supplement = read(doc("measurement"))["supplement_2024_08"]
    folder = bars or os.environ.get("LC_CONTRACT_BARS")
    intraday_stats, diffs = (dict(checked=False), set())
    if folder:
        intraday_stats, diffs = intraday(folder, local / "复算结果/来源与指纹.json", market, exceptions)
    result, missing, flips = [], [], []
    for c, m, method, end, day in calendar_pairs(market_dates):
        key = c, method
        require(key in original, "Pair absent from original register")
        orig = original.pop(key)
        require((day, end) == (orig["t"], orig["end"]), "Calendar does not reproduce source")
        stamp = notices[m]["date"] if m != "2024-08" else supplement["date"]
        release = stamp[:10]
        require(release == log[m]["Q"], "First release date")
        if method == "10th":
            require(log[m]["B"] == day, "Main clock pair date")
        record = dict(contract=c, method=method, month=m, date=day, end_proxy=end, days=None,
                      status="no_session_in_27_33", original_reason=orig["reason"], main=method == "10th",
                      spot=None, close=None, settle=None, close_basis=None, settle_basis=None,
                      strict_basis_flip=None, in_band=None, first_release=release, release_stamp=stamp,
                      first_level_available=bool(log[m]["Q_levels"]), before_release=None,
                      days_to_first_release=None, release_after_month_end=release > log[m]["end"],
                      option_overlap=None, five_minute_match=None)
        result.append(record)
        if not day:
            require(method == "30d" and orig["reason"] and not orig["F"], "Undocumented missing row")
            missing.append(dict(contract=c, method=method, reason=record["status"],
                                start=(asdate(end) - timedelta(days=33)).isoformat(),
                                stop=(asdate(end) - timedelta(days=27)).isoformat()))
            continue
        require(day[:7] == m and day < end and orig["time"] == "15:00", "Quote time")
        day_key = c, day
        bar, q, f = market[day_key], quotes.pop(key), fixed.pop(key)
        t = (asdate(end) - asdate(day)).days
        require(q["date"] == f["date"] == day and q["expiry_rule_proxy"] == f["end_proxy"]
                == bar["expiry_rule_proxy"] == end, "Archived date or proxy expiry")
        require(t == int(bar["calendar_days_left"]) == int(f["days"]) == float(orig["days"]), "Tenor")
        require(bar["settlement_flag"] == "in_range", "Unreviewed settlement flag")
        spot, last, settle = float(daily[day]["P"]), float(bar["close_price"]), float(bar["settlement_price"])
        require(min(spot, last, settle) > 0, "Nonpositive price")
        for price, fields in [
            (spot, (orig["P"], q["spot"], f["spot"])),
            (last, (orig["F"], q["close"], f["close"])),
            (settle, (q["settle"], f["settle"], bar["settlement_raw"])),
            (float(bar["volume"]), (q["volume"], orig["daily_vol"], f["volume"])),
            (float(bar["open_interest"]), (q["open_interest"],)),
            (last - spot, (q["close_minus_spot"], f["close_unit_basis"])),
            (settle - spot, (q["settle_minus_spot"], f["settle_unit_basis"])),
        ]:
            for value in fields:
                close(price, float(value))
        if method == "10th":
            for val, name in [(last, "close"), (settle, "settle"), (spot, "day_P")]:
                close(val, float(log[m][name]))
        flip = sign(last - spot) * sign(settle - spot) < 0
        record.update(status="matched", days=t, spot=spot, close=last, settle=settle,
                      close_basis=last - spot, settle_basis=settle - spot, strict_basis_flip=flip,
                      in_band=25 <= t <= 35, before_release=day < release,
                      days_to_first_release=(asdate(release) - asdate(day)).days,
                      option_overlap=day_key in options, five_minute_match=day_key not in diffs if folder else None)
        if flip:
            flips.append({k: record[k] for k in ("contract", "method", "date", "days", "main", "in_band")})
    require(not original and not quotes and not fixed, "Unexpected extra row")
    valid = [z for z in result if z["status"] == "matched"]
    keys = {(z["contract"], z["date"]) for z in valid}
    overlap = set(options) & keys
    require(overlap == {k for k, x in options.items() if x["original_pair"] == "True"}, "Option overlap")
    if folder:
        intraday_stats["fixed_distinct_checked"] = len(keys)
        intraday_stats["fixed_distinct_differences"] = len(keys & diffs)
    return dict(
        expected=len(result), matched=len(valid), distinct_contract_dates=len(keys),
        methods={name: summarize([z for z in valid if z["method"] == name]) for name in TENORS},
        missing=missing, flips=flips, option_overlap=len(overlap), option_contract_days=len(options),
        tenor_sensitivity=compare_tenors(valid), five_minute=intraday_stats,
        exchange_history_verified=False, release_time_of_quotes_verified=False,
        note="Tenth observed trading day expiry proxy. The 30d rule uses the nearest 27-33 day session. "
             "Changing dates changes information too. Pair checks do not authenticate exchange settlement. "
             "First production release ordering is by date only. Underlying and futures may share a source.",
    ), result
