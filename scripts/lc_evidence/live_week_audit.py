"""Cross-check #374 from daily presence, ISO week sets and log levels. No fitted policy."""
import argparse
from bisect import bisect_left, bisect_right
from datetime import date, timedelta
from itertools import combinations, groupby
from math import log
from pathlib import Path
from statistics import median

from . import emp_steel_timing_source as vendor
from .record import (ROOT, VERIFY, check_hashes, close, doc, fingerprints, finish, intake,
                     private_directory, read, require, rows, write_json)

MAIN = VERIFY / "lc_evidence_live_week_20261225.json"
PLAN = ROOT / "references/lc_evidence_live_week_plan_20261225.json"
OUT = VERIFY / "lc_evidence_live_week_audit_20261225.json"
FILES = list(dict.fromkeys([MAIN, PLAN, Path(__file__).resolve(), doc("intake"), *vendor.FILES]))
DAY = timedelta(days=1)
KEYS = "D U T O A".split()
SPLIT = date(2024, 5, 30)


def dates(a, b):
    return [a+DAY*i for i in range((b-a).days+1)]


def closed(trades):
    """Derive runs by scanning all intervening non-trade days, independent of trade differences."""
    seq = dates(min(trades), max(trades))
    answer = []
    for flag, group in groupby(seq, key=lambda d: d in trades):
        if not flag:
            block = list(group)
            if len(block) >= 4:
                answer.append((block[0]-DAY, block[-1]+DAY))
    return answer


def missing(a, b, labels):
    represented = {d.isocalendar()[:2] for d in labels if a <= d <= b}
    return int(any(d.isocalendar()[:2] not in represented for d in dates(a, b)))


def stock(home):
    panel = {}
    for r in intake(home, "lc_inventory.csv"):
        d = date.fromisoformat(r["date"])
        u, v, a, o = (float(r[k+"_t"]) for k in ("smelter", "downstream", "stock", "other"))
        t = a-o-float(r["total_minus_three"])
        close(t, u+v)
        panel[d] = {k: log(x) for k, x in zip(KEYS, [v, u, t, o, a])}
    return panel


def values(a, b, panel):
    return {k: 100*(panel[b][k]-panel[a][k]) for k in KEYS}


def verify_change(row, a, b, panel):
    require(row["start"] == str(a) and row["end"] == str(b) and
            int(row["days"]) == (b-a).days, "Endpoints")
    errors = []
    for k, v in values(a, b, panel).items():
        for key, target in ((k, v), ("rate_"+k, v*7/(b-a).days)):
            errors.append(abs(float(row[key])-target))
    require(max(errors) < 1e-9, "Level-to-difference accuracy")
    return max(errors)


def disclosure(cert):
    """Only pooled even-sized phase medians can carry a magnitude."""
    allowed = {("events", "results", "all", s, "per7", k, "median")
               for s in ("pre", "bridge", "post") for k in "DUTA"}
    seen = set()

    def visit(v, path):
        if isinstance(v, dict):
            require("mean" not in v, "Overlapping groups must not disclose means")
            if "median" in v:
                require(v.get("n") == 8 and path+("median",) in allowed, "Non-pooled median")
                require(round(v["median"], 2) == v["median"], "Excess precision")
                seen.add(path+("median",))
            if {"positive", "negative", "pre_up_bridge_down"} & set(v):
                require(v.get("n", 0) >= 4, "Small cell direction")
            for k, child in v.items():
                visit(child, path+(k,))
        elif isinstance(v, list):
            for child in v:
                visit(child, path+("[]",))
        elif isinstance(v, float):
            require(path in allowed, "Unexpected magnitude")

    visit(cert, ())
    require(seen == allowed, "Missing pooled medians")
    return len(seen)


def audit(study, origin):
    cert = read(MAIN)
    pooled = disclosure(cert)
    check_hashes(cert, [ROOT / k for k in cert["sha256_lf"]])
    require(read(origin / "audit.json") == cert, "Private generation")
    tables = {k: rows(origin / k, v) for k, v in cert["local_sha256"].items()}
    pairs, windows, controls = (tables[k+".csv"] for k in ("pairs", "windows", "comparisons"))
    daily, _, _, _ = vendor.market(study / "真实校准_20261225")
    trades = {date.fromisoformat(x) for x in daily}
    panel = stock(study / "第一阶段_产业依据与方程检验/研究复核")
    labels = sorted(panel)
    require(len(labels) == 118 and len(pairs) == len(labels)-1, "Label count")
    gaps = [(x, y) for x, y in closed(trades) if y-DAY > labels[0] and x < labels[-1]]
    missing_days = {d for x, y in gaps for d in dates(x+DAY, y-DAY)}
    official = {}
    for _, name, a, b in read(PLAN)["official"]:
        for d in dates(date.fromisoformat(a), date.fromisoformat(b)):
            official[d] = a[:4]+name
    require(not trades.intersection(official) and all(any(d in official for d in dates(x+DAY, y-DAY))
                                                       for x, y in gaps), "Holiday crosswalk")
    errors, checked = [], []
    for z, a, b in zip(pairs, labels, labels[1:]):
        err = verify_change(z, a, b, panel)
        errors.append(err)
        covered = min(trades) <= a and b <= max(trades)
        span = set(dates(a+DAY, b))
        flags = dict(known=int(covered), H=int(bool(span & missing_days)) if covered else -1,
                     close_on_label=int(b in missing_days) if covered else -1, L=int(len(span) > 7),
                     omitted=missing(a, b, labels), holiday=int(bool(span.intersection(official))),
                     trade_days=len(trades.intersection(span)) if covered else -1)
        for k, v in flags.items():
            require(int(z[k]) == v, "Pair membership "+k)
        require(z["part"] == ("inside" if a >= SPLIT else "earlier"), "Partition")
        checked.append(dict(date=str(b), error=err, **flags))
    timeline = cert["events"]["timeline"]
    require(len(timeline) == len(gaps), "Gap count")
    expected = {}
    for (x, y), mark in zip(gaps, timeline):
        i, j = bisect_right(labels, x)-1, bisect_left(labels, y)
        require(i > 0 and j+1 < len(labels), "Partial holiday coverage")
        p, q = labels[i], labels[j]
        require([mark[k] for k in ("last", "reopened", "pre", "first")] == list(map(str, (x, y, p, q)))
                and mark["interim"] == list(map(str, labels[i+1:j]))
                and mark["lead"] == (x-p).days and mark["lag"] == (q-y).days
                and mark["holiday"] == "|".join(sorted(set(official[d] for d in dates(x+DAY, y-DAY)
                                                              if d in official))), "Event dates")
        for stage, ix, jx in [("pre", i-1, i), ("bridge", i, j), ("post", j, j+1), ("combined", i, j+1)]:
            expected[str(x), stage] = (labels[ix], labels[jx], j-i-1)
    require(len(windows) == len(expected) == 4*len(gaps), "Event phases")
    spans = {7, 14, *((b-a).days for a, b, _ in expected.values())}
    wanted = {(a, b) for a, b in combinations(labels, 2) if (b-a).days in spans and
              min(trades) <= a < b <= max(trades) and not missing_days.intersection(dates(a+DAY, b))}
    pool = []
    for r in controls:
        a, b = date.fromisoformat(r["start"]), date.fromisoformat(r["end"])
        require((a, b) in wanted, "Duplicate or unexpected control")
        wanted.remove((a, b))
        errors.append(verify_change(r, a, b, panel))
        mid = [t for t in labels if a < t < b]
        folded = (b-a).days == 14 and mid == [a+DAY*7]
        adjacent = (b-a).days == 7 and not mid
        require(int(r["two7"]) == folded and int(r["adjacent7"]) == adjacent and
                int(r["interior"]) == len(mid), "Midpoint test")
        pool.append(dict(n=(b-a).days, adjacent=adjacent, folded=folded, **values(a, b, panel)))
    require(not wanted, "Missing controls")
    supported = 0
    for r in windows:
        a, b, n = expected.pop((r["last"], r["stage"]))
        err = verify_change(r, a, b, panel)
        errors.append(err)
        require(int(r["omitted"]) == missing(a, b, labels) and n == int(r["interim"]), "ISO week")
        require(int(r["known"]) and int(r["H"]) == bool(missing_days.intersection(dates(a+DAY, b))),
                "Stage closure exposure")
        diff = values(a, b, panel)
        for arm, choice in (("equal", [z for z in pool if z["n"] == (b-a).days]),
                            ("reference", [z for z in pool if z["adjacent"]]),
                            ("middle", [z for z in pool if z["folded"] and (b-a).days == 14])):
            require(int(r[arm+"_n"]) == len(choice), "Control support")
            for k in KEYS:
                got = r[arm+"_"+k]
                if len(choice) < 3:
                    require(got == "", "Unsupported comparison")
                else:
                    target = diff[k]*(7/(b-a).days if arm == "reference" else 1)
                    error = abs(float(got)-median(target-z[k] for z in choice))
                    require(error < 1e-9, "Matched comparison")
                    errors.append(error)
                    supported += 1
    require(not expected, "Incomplete event scan")
    for group in ("all", "earlier", "inside"):
        for stage in ("pre", "bridge", "post", "combined"):
            group_rows = [z for z in windows if z["stage"] == stage and (group == "all" or z["part"] == group)]
            summary = cert["events"]["results"][group][stage]
            require(summary["n"] == len(group_rows), "Event group size")
            for k, z in summary.get("changes", {}).items():
                xs = [float(r[k]) for r in group_rows]
                require(z["n"] == len(xs) and z["positive"] == sum(v > 0 for v in xs)
                        and z["negative"] == sum(v < 0 for v in xs), "Event signs")
            for k, z in summary.get("per7", {}).items():
                xs = [float(r["rate_"+k]) for r in group_rows]
                require(len(xs) == 8 and z["median"] == round(median(xs), 2), "Pooled median")
    result = dict(sha256_lf=fingerprints(FILES), labels=len(labels), pairs=len(pairs),
                  long_holidays=len(gaps), phase_rows=len(windows), comparisons=len(pool),
                  paired_effects=supported, pooled_medians=pooled, max_error=max(errors), tolerance=1e-9)
    return result, {"crosscheck.csv": checked}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--origin", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--public", action="store_true")
    a = p.parse_args()
    result, tables = audit(a.study, a.origin)
    report = finish(private_directory(a.out), result, tables)
    if a.public:
        write_json(OUT, report)
    else:
        require(read(OUT) == report, "Audit replay")
    print({k: v for k, v in report.items() if not isinstance(v, dict)})


if __name__ == "__main__":
    main()
