"""Which part of each LC price change was already over when the plan appeared?"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from datetime import datetime
from math import log
from pathlib import Path

import numpy as np

from . import emp_inputs as historical
from .record import (ROOT, VERIFY, check_hashes, close, fingerprints, finish, mapped, months,
                     private_directory, read, require, rows, write_json)

DOC = ROOT / "references/lc_evidence_emp_inputs_notice_20261225.json"
PLAN = read(DOC)
GAP_DOC = ROOT / "references/lc_evidence_emp_inputs_gap_20261225.json"
GAP = read(GAP_DOC)
OUT = VERIFY / DOC.name
PRIOR = VERIFY / "lc_evidence_sc_plan_signal_20261225.json"
PRICES = VERIFY / "lc_evidence_quote_split_20261225.json"
FILES = [DOC, GAP_DOC, PRIOR, PRICES, historical.OUT, Path(__file__).resolve(),
         Path(__file__).with_name("quote_split.py").resolve(),
         Path(__file__).with_name("late_overlap.py").resolve()]
DATES = months(*PLAN["date_span"])
LEVELS = ["2024-06", *DATES]
PARTS = ["full", *PLAN["terms"]]
ADJ = ["pre3", "post3"]


def source_rows(base, archive):
    notices = base / "供给扩张_20261225/排产信号A/核验"
    require(read(notices/"audit.json") == read(PRIOR), "Dated plan audit")
    hashes = read(PRIOR)["local_sha256"]
    levels = mapped(rows(notices/"levels.csv", hashes["levels.csv"]), "month")
    links = rows(notices/"links.csv", hashes["links.csv"])
    require(list(levels) == LEVELS and
            [r["release"] for r in levels.values()] == sorted({r["release"] for r in levels.values()}),
            "Plan calendar")
    h = historical.validate(read(historical.OUT))
    require(read(archive/"audit.json") == h, "Input calendar audit")
    return levels, links, mapped(rows(archive/"inputs.csv", h["local_sha256"]["inputs.csv"]), "month")


def locate(sessions, stamp, left, right):
    """Strictly separated trading dates. The intervening segment remains ambiguous."""
    d = datetime.strptime(stamp, "%Y-%m-%d %H:%M").date().isoformat()
    a, b = bisect_left(sessions, d)-1, bisect_right(sessions, d)
    require(0 <= a < b < len(sessions) and left < d, "Bracket or return start")
    tag = "prior" if right > d else "same" if right == d else "late"
    return a, b, tag


def returns(spot, data, contract, dates):
    from .late_overlap import quote

    values = []
    flags = []
    for d in dates:
        require(d in spot and (contract, d) in data, "Missing event quote on " + d)
        bar = data[contract, d]
        if [contract, d] == GAP["missing_settlement"]:
            o, h, l, c, v, p, s = (float(bar[k]) for k in "ohlcvps")
            require(s == 0. and 0 < l <= min(o, c) <= max(o, c) <= h and v > 0 and p > 0,
                    "Unexpected LC2411 exception")
            ok = False
        else:
            c, s, ok = quote(bar)
        values.append([log(spot[d]), log(c), log(s) if s else np.nan])
        if not ok:
            flags.append(d)
    p, c, s = np.asarray(values).T
    return np.stack((p, c, s, c-p, s-p)), sorted(set(flags))


def gap_quote(smm, spot):
    from scripts import verify_core_workbooks as v

    wb, _ = v.load_source(smm, "smm")
    source = {}
    try:
        s = wb[v.PRICE_SHEET]
        require(s["C3"].value == "碳酸锂（99.5%电池级/国产,元/吨）", "Backup grade")
        for r in s.iter_rows(min_row=4, max_col=3, values_only=True):
            d = v.observation_date(r[1])
            if d and GAP["common_start"] <= (t := str(d)[:10])[:7] <= GAP["common_end"]:
                require(t not in source and v.number(r[2]) and r[2] > 0, "Backup date")
                source[t] = float(r[2])
    finally:
        wb.close()
    same = set(spot) & set(source)
    diffs = sum(abs(source[t]-spot[t]) > GAP["tolerance"] for t in same)
    require(set(source)-set(spot) == {GAP["date"]} and len(same) == 346 and diffs == 8,
            "Backup has other coverage")
    return {GAP["date"]: source[GAP["date"]]}, dict(overlap=len(same), different=diffs)


def split(base, book, smm, levels, links):
    from . import quote_split as quotes

    quotes.validate(read(PRICES))
    calendar, spot, _, codes, data = quotes.inputs(base, book)
    extra, match = gap_quote(smm, spot)
    spot.update(extra)
    days = sorted(d for group in calendar.values() for d in group)
    require(len(days) == len(set(days)), "Duplicate session")
    rows_out, adjacent, ranges = [], [], []
    k = PLAN["steps"]
    for seq, t in enumerate(DATES):
        packet = [r for r in links if r["month"] == t and int(r["rank"]) in PLAN["shifts"]]
        require([int(r["rank"]) for r in packet] == PLAN["shifts"], "Rank schedule")
        prior, now = levels[LEVELS[seq]], levels[t]
        g = log(float(now["planned_t"])/float(prior["planned_t"]))
        dc = log(int(now["days"])/int(prior["days"]))
        common = dict(month=t, stamp=now["release"], contract=codes[t], plan=g, day_plan=g-dc,
                      backup=t == GAP["month"])
        for r in packet:
            rank = int(r["rank"])
            left, right = r["previous"], r["current"]
            require(left == calendar[LEVELS[seq]][rank-1] and right == calendar[t][rank-1]
                    and r["release"] == now["release"] and r["old_release"] == prior["release"],
                    "Quote and announcement clocks")
            close(g, float(r["plan"]), 1.e-12)
            close(g-dc, float(r["plan_daily"]), 1.e-12)
            a, b, label = locate(days, r["release"], left, right)
            require((days[a] in extra) == common["backup"]
                    and not extra.keys() & {left, right, days[b], days[a-k], days[b+k]},
                    "Unexpected use of secondary spot source")
            both = label == "prior" and prior["release"][:10] < left
            require((label == "prior") == (r["prior"] == "True")
                    and both == (r["both_legs"] == "True"), "Eligibility changed")
            if rank == PLAN["rank"]:
                require(a >= k and b+k < len(days), "Three-session comparison")
                s, f = days[a-k], days[b+k]
                require(prior["release"][:10] < s and
                        (t == DATES[-1] or f < levels[DATES[seq+1]]["release"][:10]),
                        "Intervening plan date")
                ranges.append((s, f))
                z, flags = returns(spot, data, codes[t], [s, days[a], days[b], f])
                for side, series in zip(PLAN["sides"], z, strict=True):
                    valid_pair = bool(np.isfinite(series).all())
                    require(valid_pair == (not common["backup"] or "settle" not in side),
                            "Paired score support")
                    adjacent.append(dict(**common, before=s, L=days[a], R=days[b], after=f,
                                         side=side, flags="|".join(flags), valid_pair=valid_pair,
                                         pre3=series[1]-series[0] if valid_pair else None,
                                         post3=series[3]-series[2] if valid_pair else None))
            valid = label == "prior"
            dates = [left, days[a], days[b], right] if valid else [left, right]
            z, flags = returns(spot, data, codes[t], dates)
            require(np.isfinite(z).all(), "Missing price in return split")
            close(z[0, -1]-z[0, 0], float(r["nominal"]), 1.e-12)
            for side, series in zip(PLAN["sides"], z, strict=True):
                diff = series[-1]-series[0]
                parts = np.diff(series) if valid else [None]*3
                if valid:
                    close(sum(parts), diff, 1.e-12)
                rows_out.append(dict(**common, rank=rank, side=side, previous=left, current=right,
                                     L=days[a], R=days[b], order=label, both=both,
                                     pre_steps=a-days.index(left) if valid else None, cross_steps=b-a,
                                     post_steps=days.index(right)-b if valid else None,
                                     flags="|".join(flags), full=diff,
                                     **dict(zip(PLAN["terms"], parts, strict=True))))
    overlapping = sum(a[1] >= b[0] for a, b in zip(ranges, ranges[1:]))
    return rows_out, adjacent, overlapping, match


def corr(a, b):
    aa, bb = a-a.mean(), b-b.mean()
    size = np.linalg.norm(aa)*np.linalg.norm(bb)
    require(size > 1.e-12 and len(a) >= PLAN["min_n"], "Insufficient variation or pairs")
    return float(aa @ bb / size)


def contributions(segment, unit, adjacent=False):
    term = "day_plan" if unit == "daily" else "plan"
    g = np.array([r[term] for r in segment])
    values = np.array([[r[k] for r in segment] for k in (ADJ if adjacent else PARTS)])
    if adjacent:
        return [corr(g, side) for side in values]
    parts = (values-values.mean(axis=1, keepdims=True)) @ (g-g.mean())
    parts /= np.linalg.norm(values[0]-values[0].mean()) * np.linalg.norm(g-g.mean())
    require(np.isfinite(parts).all() and len(g) >= PLAN["min_n"], "Invalid contribution")
    close(parts[0], corr(g, values[0]), 1.e-12)
    close(parts[0], parts[1:].sum(), 1.e-12)
    return list(parts)


def partial(values, controls):
    z = np.column_stack([np.ones(len(values)), *controls])
    errors = values-z @ historical.fit(z, values)
    return corr(*errors.T)


def link(rows_in, y, signal, unit):
    suffix = "_daily" if unit == "daily" else ""
    def v(k):
        return np.array([r[k] for r in rows_in])
    out = v(y+suffix if y == "primary" else y)
    plan = v("plan"+suffix)
    z = v(signal) if signal != "plan" else plan
    joint = np.column_stack([z, out])
    quote = v("p")
    other = plan if signal != "plan" else v("ore")
    return [corr(z, out), partial(joint, [quote]), partial(joint, [quote, other])]


def inputs(levels, data):
    """Record pre-announcement monthly windows and distinguish hindsight monthly prices."""
    d = list(data)
    result = []
    for i, t in enumerate(DATES):
        if t not in data:
            continue
        m = LEVELS[i]
        u, v = levels[m], levels[t]
        growth = lambda name: log(float(v[name])/float(u[name]))
        ratio = lambda x: float(x["sc_t"])/(float(x["primary_t"])-float(x["sc_t"]))
        g, r, delta = growth("planned_t"), growth("primary_t"), growth("days")
        for h in PLAN["input_lags"]:
            k = d.index(t)-h
            a, b = data[d[k-1]], data[d[k]]
            prior = d[k] < v["release"][:7]
            require(prior == (h > 0), "Classification of completed months")
            change = lambda name: log(float(b[name])/float(a[name]))
            cs = change("cost_spodumene_cny_t")
            result.append(dict(month=t, release=v["release"], lag=h, completed=prior,
                               older=d[k-1], newer=d[k], p=change("lc_spot_cny_t"),
                               ore=change("sc6_cny_t"), cost_sc=cs,
                               cost_gap=cs-change("cost_lepidolite_cny_t"),
                               plan=g, plan_daily=g-delta, rel=log(ratio(v)/ratio(u)),
                               primary=r, primary_daily=r-delta))
    require(len(result) == 45, "15 common changes by three offsets")
    return result


def summarize(items, fn, amount, include_inputs=False):
    main = fn(items)
    deleted = []
    def footprint(r):
        m = r["month"]
        touched = {m, LEVELS[LEVELS.index(m)-1]}
        if include_inputs:
            touched.update((r["older"], r["newer"]))
        return touched

    for t in sorted(set.union(*(footprint(r) for r in items))):
        subset = [r for r in items if t not in footprint(r)]
        if PLAN["min_n"] <= len(subset) < len(items):
            deleted.append(fn(subset))
    require(len(main) == amount and len(deleted) > 0, "Deletion support")
    def rounded(x):
        return [round(float(v), 9) for v in x]
    return dict(n=len(items), main=rounded(main), lo=rounded(np.min(deleted, axis=0)),
                hi=rounded(np.max(deleted, axis=0)), drops=len(deleted))


def summaries(pieces, paired, links):
    split, equal, physical = [], [], []
    for unit in ("monthly", "daily"):
        for side in PLAN["sides"]:
            eq = [r for r in paired if r["side"] == side and r["valid_pair"]]
            equal.append(dict(unit=unit, side=side,
                              **summarize(eq, lambda a: contributions(a, unit, True), 2)))
            for rank in PLAN["shifts"]:
                active = [r for r in pieces if r["rank"] == rank and r["side"] == side
                          and r["order"] == "prior"]
                for label in PLAN["samples"]:
                    block = [r for r in active if label == "prior" or
                             (label == "both" and r["both"]) or
                             (label == "early" and r["month"] <= PLAN["early_end"]) or
                             (label == "late" and r["month"] > PLAN["early_end"])]
                    split.append(dict(unit=unit, side=side, rank=rank, cohort=label,
                                      **summarize(block, lambda a: contributions(a, unit), 4)))
        for y in PLAN["outcomes"]:
            for term in PLAN["first_stage_signals"]:
                for lag in PLAN["input_lags"]:
                    cohort = [r for r in links if r["lag"] == lag]
                    z = summarize(cohort, lambda a: link(a, y, term, unit), 3)
                    extra = summarize(cohort, lambda a: link(a, y, term, unit), 3, include_inputs=True)
                    require(extra["main"] == z["main"], "Unchanged main sample")
                    physical.append(dict(unit=unit, target=y, signal=term, lag=lag, **z,
                                         all_levels={k: extra[k] for k in ("lo", "hi", "drops")}))
    clocks = []
    for rank in PLAN["shifts"]:
        subset = [r for r in pieces if r["rank"] == rank and r["side"] == "spot"]
        seq = [r for r in subset if r["order"] == "prior"]
        clocks.append(dict(rank=rank, prior=len(seq), both=sum(r["both"] for r in seq),
                           late=sum(r["order"] == "late" for r in subset),
                           same=sum(r["order"] == "same" for r in subset),
                           zero_post=sum(r["post_steps"] == 0 for r in seq),
                           trading_steps=[sum(r[k+"_steps"] for r in seq) for k in PLAN["terms"]],
                           settlement_flagged=sum(bool(r["flags"]) for r in seq)))
    return dict(split=split, equal=equal, physical=physical, clocks=clocks,
                flagged_3=sum(bool(r["flags"]) for r in paired if r["side"] == "spot"))


def restricted(pieces, paired, exclude_flags=False):
    """Keep one workbook vintage. Optionally remove dates with flagged settlements too."""
    checks = []
    for side in PLAN["sides"]:
        for unit in ("monthly", "daily"):
            common = [r for r in paired if r["side"] == side and not r["backup"]
                      and not (exclude_flags and r["flags"])]
            full = [r for r in pieces if r["rank"] == PLAN["rank"] and r["side"] == side
                    and not r["backup"] and r["order"] == "prior"
                    and not (exclude_flags and r["flags"])]
            checks.append(dict(side=side, unit=unit, n=len(full), n_equal=len(common),
                               split=contributions(full, unit), equal=contributions(common, unit, True)))
    return checks


def run(base, book, smm, archive, out):
    out = private_directory(out)
    levels, links, data = source_rows(base, archive)
    pieces, paired, overlaps, match = split(base, book, smm, levels, links)
    subset = inputs(levels, data)
    record = dict(sha256_lf=fingerprints(FILES), plan=PLAN, adjacent_overlaps=overlaps, backup=match,
                  primary_only=restricted(pieces, paired), no_flags=restricted(pieces, paired, True),
                  **summaries(pieces, paired, subset))
    return finish(out, record, {"segments.csv": pieces, "adjacent.csv": paired, "inputs.csv": subset})


def validate(v):
    check_hashes(v, FILES)
    require(v["plan"] == PLAN and [len(v[k]) for k in ("split", "equal", "physical")] == [120, 10, 48]
            and set(v["local_sha256"]) == {"segments.csv", "adjacent.csv", "inputs.csv"},
            "Expected certificates")
    return v


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "book", "smm", "inputs", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--publish", action="store_true")
    args = p.parse_args()
    audit = validate(run(args.base, args.book, args.smm, args.inputs, args.out))
    if args.publish:
        write_json(OUT, audit)
    print(audit["clocks"])
