"""216 quote vintages: coverage and common-date arithmetic only. No interpolation or splicing."""

import argparse
import math
import re
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from statistics import median

from .record import (ROOT, VERIFY, close, digest, finish, fingerprints, mapped, months,
                     private_directory, read, require, rows)

DOC = ROOT / "references/lc_evidence_emp216_monthly_20261225.json"
OUT = VERIFY / DOC.name
CONFIG = read(DOC)
CERTS = {k: VERIFY / f"lc_evidence_emp{k}_20261225.json" for k in ("216", "_inputs", "_market")}
FILES = [DOC, Path(__file__), *CERTS.values()]
DATES = months(*CONFIG["period"])
COLUMNS = CONFIG["selected"]
LIMIT = CONFIG["minimum"]


def source(run, key, filename):
    sub = {"216": "216A", "_inputs": "投入A", "_market": "市场A"}[key]
    return rows(run / sub / filename, read(CERTS[key])["local_sha256"][filename])


def stamp(v):
    if isinstance(v, datetime):
        return v.date().isoformat()
    if isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
        return date.fromisoformat(v).isoformat()
    return None


def collect_old(folder):
    import openpyxl
    data = {r["key"]: {} for r in CONFIG["rows"]}
    flags = []
    for key, book in CONFIG["books"].items():
        path = folder / book["name"]
        require(digest(path) == book["sha256"], "Prior archive changed " + key)
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True, keep_links=False)
        try:
            groups = defaultdict(list)
            for r in CONFIG["rows"]:
                if r["book"] == key:
                    groups[r["sheet"]].append(r)
            for sheet, specs in groups.items():
                offset = ord(specs[0]["day"]) - 65
                size = max(ord(r["column"]) - 64 for r in specs)
                for n, row in enumerate(wb[sheet].iter_rows(max_col=size, values_only=True), 1):
                    day = stamp(row[offset])
                    for r in specs:
                        v = row[ord(r["column"]) - 65]
                        if n == r["header_row"]:
                            require(v == r["label"], "Header " + r["key"])
                        if not day or v is None:
                            continue
                        k = r["key"]
                        if v == "#N/A":
                            flags.append(dict(series=k, day=day, row=n, value=v))
                            continue
                        require(type(v) in (int, float) and math.isfinite(v), "Nonnumeric " + k)
                        require(day not in data[k], "Repeat date " + k)
                        if v <= 0:
                            flags.append(dict(series=k, day=day, row=n, value=v))
                            continue
                        data[k][day] = v * r["factor"]
        finally:
            wb.close()
    return data, flags


def collect_new(run):
    raw = source(run, "216", "daily.csv")
    data = {k: {} for k in COLUMNS}
    for r in raw:
        k = r["column"]
        if k in data:
            require(r["unit"] == "元/吨" and r["day"] not in data[k] and float(r["value"]) > 0,
                    "Unit, date or price " + k)
            data[k][r["day"]] = float(r["value"])
    return data


def mean(data, keys):
    return math.fsum(data[d] for d in sorted(keys)) / len(keys) if keys else None


def summarize(data):
    output = {}
    for k, values in data.items():
        by = defaultdict(dict)
        for day, x in values.items():
            require(day[:7] in DATES, "Calendar")
            by[day[:7]][day] = x
        for m in DATES:
            days = by.get(m, {})
            edge = m in (min(by), max(by))
            output[k, m] = dict(month=m, key=k, unit="元/吨", n=len(days), first=min(days, default=None),
                                last=max(days, default=None), mean=mean(days, days),
                                partial=int(edge), thin=int(len(days) < LIMIT),
                                screen=int(not edge and len(days) >= LIMIT), calendar=days)
    return output


def check_archives(run, table, data):
    src = source(run, "216", "monthly.csv")
    covered = set()
    for r in src:
        k = r["column"]
        if k not in COLUMNS:
            continue
        row = table[k, r["month"]]
        require((k, r["month"]) not in covered and int(r["count"]) == row["n"] and
                int(r["partial"]) == row["partial"] and int(r["thin"]) == row["thin"] and
                r["first_day"] == (row["first"] or "") and r["last_day"] == (row["last"] or ""), "216 monthly")
        if row["n"]:
            close(float(r["mean"]), row["mean"])
        else:
            require(not r["mean"], "Missing month")
        covered.add((k, r["month"]))
    require(len(covered) == len(DATES) * len(COLUMNS), "216 grid")
    core = mapped(source(run, "_inputs", "inputs.csv"), "month")
    market = mapped(source(run, "_market", "monthly.csv"), "month")
    require(sorted(core) == months("2020-01", "2025-09") and sorted(market) == months("2024-05", "2026-06"),
            "Previous calendar")
    checks = []
    for m, x in core.items():
        a = table["smm_battery", m]
        require(a["n"] == int(x["lc_spot_quote_days"]), "Core coverage")
        close(a["mean"], float(x["lc_spot_cny_t"]), 1.e-6)
        for k in "BE":
            checks.append(dict(scale="month", month=m, column=k, day="", prior=a["mean"],
                               new=table[k, m]["mean"]))
    for m, x in market.items():
        t = x["day"]
        close(data["dw_battery"][t], float(x["spot"]))
        for k in "BE":
            checks.append(dict(scale="day10", month=m, column=k, day=t, prior=float(x["spot"]),
                               new=data[k].get(t)))
    return checks


def match(new, base):
    """Exact difference identities on the old full-month denominator."""
    x, y = new["calendar"], base["calendar"]
    days = sorted(x.keys() & y.keys())
    a, b = mean(x, days), mean(y, days)
    u, v = new["mean"], base["mean"]
    r = dict(month=new["month"], new=new["key"], old=base["key"], n_new=len(x), n_old=len(y),
             n_shared=len(days), n_equal=sum(abs(x[d]-y[d]) <= 1.e-6 for d in days),
             n_only_new=len(x)-len(days), n_only_old=len(y)-len(days), mean_new=u, mean_old=v,
             shared_new=a, shared_old=b, identical_dates=int(bool(days) and len(x)==len(y)==len(days)),
             screen=int(new["screen"] and base["screen"] and len(days) >= LIMIT),
             all_gap=None if u is None or v is None else u/v - 1.,
             quotes=None, date_new=None, date_old=None, same_gap=None)
    if days:
        r.update(quotes=(a-b)/v, date_new=(u-a)/v, date_old=(b-v)/v, same_gap=a/b - 1.)
        close(r["all_gap"], r["quotes"] + r["date_new"] + r["date_old"])
    return r


def profile(records):
    valid = [r for r in records if r["screen"]]
    require(len(valid) > 0, "Empty shared coverage")
    all_months = [r for r in records if r["all_gap"] is not None]
    return dict(old=records[0]["old"], new=records[0]["new"],
                n=len(all_months), first=all_months[0]["month"], last=all_months[-1]["month"],
                common_dates=sum(r["n_shared"] for r in records), equal_dates=sum(r["n_equal"] for r in records),
                identical_calendars=sum(r["identical_dates"] for r in records), usable=len(valid),
                all_abs_pct=median(abs(r["all_gap"])*100 for r in valid),
                same_abs_pct=median(abs(r["same_gap"])*100 for r in valid),
                max_same_pct=max(abs(r["same_gap"])*100 for r in valid),
                calendar_abs_pct=median(abs(r["date_new"] + r["date_old"])*100 for r in valid))


def bridge(table, code, known):
    left = {m for m in DATES if table[code, m]["n"]}
    screened = {m for m in left if table[code, m]["screen"]}
    overlap = left & known
    fresh = left - known
    return dict(new=code, n=len(left), first=min(left), last=max(left), screened=len(screened),
                overlap=len(overlap), earlier=sum(m < min(known) for m in fresh),
                internal=sum(min(known) < m < max(known) for m in fresh),
                later=sum(m > max(known) for m in fresh), later_screen=sum(m > max(known) for m in screened),
                later_screen_end=max((m for m in screened if m > max(known)), default=None))


def incremental(table, k, refs):
    result = []
    for m in DATES:
        archive = [table[ref, m] for ref in refs]
        old = set().union(*(r["calendar"] for r in archive))
        new = set(table[k, m]["calendar"])
        result.append(dict(month=m, column=k, old_sources="|".join(refs), archive_count=len(old),
                           incoming_count=len(new), joint=len(new & old), old_only=len(old - new),
                           new_only=len(new - old), old_screen=int(any(r["screen"] for r in archive)),
                           new_screen=table[k, m]["screen"]))
    return result


def run(folder, run_dir, out):
    out = private_directory(out)
    prior, flags = collect_old(folder)
    values = {**prior, **collect_new(run_dir)}
    table = summarize(values)
    checks = check_archives(run_dir, table, values)
    targets = [(k, r["key"]) for r in CONFIG["rows"] for k in r["match"]]
    targets.extend(("dw_" + s, "smm_" + s) for s in ("battery", "industry", "hydroxide", "lfp"))
    all_pairs, stats = [], []
    for new, old in targets:
        compare = [match(table[new, m], table[old, m]) for m in DATES]
        stats.append(profile(compare))
        all_pairs.extend(compare)
    coverage = {k: dict(days=len(v), first=min(v), last=max(v),
                        zero=sum(x["series"] == k and x["value"] == 0 for x in flags),
                        missing=sum(x["series"] == k and x["value"] == "#N/A" for x in flags),
                        months=sum(table[k, m]["n"] > 0 for m in DATES),
                        screened=sum(table[k, m]["screen"] for m in DATES)) for k, v in values.items()}
    expansions, increments = [], []
    for k in COLUMNS:
        refs = [b for a, b in targets if a == k]
        if refs:
            known = {m for m in DATES if any(table[ref, m]["n"] for ref in refs)}
            monthly = incremental(table, k, refs)
            increments.extend(monthly)
            expansions.append(dict(**bridge(table, k, known),
                                   only_days=sum(r["new_only"] for r in monthly),
                                   common_days=sum(r["joint"] for r in monthly),
                                   adds_screened=sum(r["new_screen"] and not r["old_screen"] for r in monthly),
                                   tail_days=sum(r["new_only"] for r in monthly if r["month"] > "2025-09"),
                                   tail_screened=sum(r["new_screen"] for r in monthly if r["month"] > "2025-09")))
    block = []
    for name in ("month", "day10"):
        for k in "BE":
            subset = [r for r in checks if r["scale"] == name and r["column"] == k]
            paired = [r for r in subset if r["new"]]
            block.append(dict(scale=name, column=k, total=len(subset), joint=len(paired),
                              equal=sum(abs(r["new"] - r["prior"]) < 1.e-6 for r in paired),
                              median_abs_pct=median(100*abs(r["new"]/r["prior"] - 1) for r in paired)))
    grid = [{k: v for k, v in r.items() if k != "calendar"} for r in table.values()]
    summary = dict(sha256_lf=fingerprints(FILES), coverage=coverage, pairs=stats,
                   against_core=[bridge(table, k, set(months("2020-01", "2025-09"))) for k in "BE"],
                   against_archives=expansions, fixed=block)
    return finish(out, summary, {"monthly.csv": grid, "paired.csv": all_pairs, "excluded.csv": flags,
                                 "increments.csv": increments,
                                 "prior_checks.csv": checks})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--archives", type=Path, required=True)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    print(run(a.archives, a.run, a.out)["fixed"])
