"""LC #374. Align inventory labels with observed trade gaps and annual circulars."""
import argparse
import json
from collections import Counter, defaultdict
from datetime import date, timedelta
from math import isfinite, log
from pathlib import Path
from statistics import mean, median

from .record import (ROOT, VERIFY, close, digest, doc, fingerprints, finish, intake,
                     months, private_directory, read, require, write_json)

PLAN = ROOT / "references/lc_evidence_live_week_plan_20261225.json"
require(digest(PLAN, True) == "ce1ce253ff47f222c0179d47b81d615532479459f65814fdf105ef1057c17bf5",
        "Changed 374 rule")
RULE = read(PLAN)
OLD = ROOT / "references/lc_phase1_gfex_extra_20261216.json"
EXTRA = ROOT / "references/lc_evidence_emp_validation_20261225.json"
ANNUAL = VERIFY / RULE["annual_source"]
OUT = VERIFY / "lc_evidence_live_week_20261225.json"
FILES = [PLAN, Path(__file__).resolve(), OLD, EXTRA, ANNUAL, doc("intake")]
SPLIT = date.fromisoformat(RULE["split"])
DAY = timedelta(days=1)
WEEK = timedelta(days=RULE["cadence_days"])
SERIES = tuple(RULE["series"])
PHASES = ("pre", "bridge", "post", "combined")
GROUPS = ("all", "earlier", "inside")


def calendar(study, home):
    old = {r["name"]: r["sha256"] for r in read(OLD)["files"]}
    new = read(EXTRA)["sources"]
    daily = set()
    for t in months("2024-01", "2026-12"):
        k = "sina" + t[2:].replace("-", "")
        if t <= "2026-09":
            path = home / "补采_期货" / ("sina_lc" + k[4:] + ".txt")
            wanted = old[path.name]
        else:
            path = study / "真实校准_20261225/后段核对来源A" / (k + ".txt")
            wanted = new[k]["sha256"]
        require(digest(path) == wanted, "Daily trade file")
        text = path.read_text(encoding="utf8")
        bars = json.JSONDecoder().raw_decode(text[text.index("[{"):])[0]
        require(len(bars) == len({z["d"] for z in bars}) > 0, "Contract dates")
        daily.update(date.fromisoformat(z["d"]) for z in bars)
    return sorted(daily)


def notices(study):
    require(digest(ANNUAL, True) == RULE["annual_sha256_lf"], "Annual schedule registration")
    folder = study / "夜间推进_20261223/冬季产量原件"
    sources = read(ANNUAL)["sources"]
    links = {}
    holidays = {}
    for key, name, start, end in RULE["official"]:
        if key not in links:
            z = sources[key]
            require(digest(folder / z["file"]) == z["sha256"] and
                    digest(folder / (key + ".json")) == z["receipt_sha256"], "Annual circular")
            links[key] = {k: z[k] for k in ("url", "posted", "sha256", "receipt_sha256")}
        a, b = date.fromisoformat(start), date.fromisoformat(end)
        require(a <= b and key == "cal" + start[2:4], "Holiday year")
        for i in range((b-a).days+1):
            d = a + DAY*i
            require(d not in holidays, "Overlapping holiday")
            holidays[d] = start[:4] + name
    return holidays, links


def levels(home):
    raw = intake(home, "lc_inventory.csv")
    data = {}
    for z in raw:
        d = date.fromisoformat(z["date"])
        u, v, o, a = (float(z[k]) for k in ("smelter_t", "downstream_t", "other_t", "stock_t"))
        require(all(isfinite(x) and x > 0 for x in (u, v, o, a)), "Stock level")
        gap = a-u-v-o
        close(gap, float(z["total_minus_three"]))
        require(abs(gap) <= 1 and d not in data, "Inventory identity")
        data[d] = dict(U=u, D=v, T=u+v, O=o, A=a, gap=gap)
    require(len(data) == RULE["weekly_count"] and list(data) == sorted(data) and
            [min(data).isoformat(), max(data).isoformat()] == RULE["sample"] and SPLIT in data,
            "Label span or order")
    return data


def gaps(days, labels):
    """Open trade gaps intersecting the inventory span, including boundary cases."""
    return [(a, b) for a, b in zip(days, days[1:])
            if (b-a).days >= RULE["gap_days"] and b-DAY > labels[0] and a < labels[-1]]


def flags(a, b, days, closures, holidays):
    require(a < b, "Label order")
    known = days[0] <= a and b <= days[-1]
    # Both endpoint rules are intentional. The left label has already been observed.
    hit = [x for x, y in closures if x < b and y-DAY > a]
    nonempty = sorted({v for k, v in holidays.items() if a < k <= b})
    elapsed = (b-a).days
    mondays = (b-timedelta(days=b.weekday())) - (a-timedelta(days=a.weekday()))
    return dict(known=int(known), holiday=int(bool(nonempty)), holiday_names="|".join(nonempty),
                H=int(bool(hit)) if known else -1, L=int(elapsed > WEEK.days),
                omitted=int(mondays > WEEK), days=elapsed,
                trade_days=sum(a < d <= b for d in days) if known else -1,
                close_on_label=int(any(x < b < y for x, y in closures)) if known else -1)


def change(a, b, data):
    require(a < b, "Change order")
    diff = {k: 100*log(data[b][k]/data[a][k]) for k in SERIES}
    rates = {"rate_"+k: x*WEEK.days/(b-a).days for k, x in diff.items()}
    return dict(start=a.isoformat(), end=b.isoformat(), days=(b-a).days, **diff, **rates)


def phase_dates(labels, left, right):
    before = [x for x in labels if x <= left]
    after = [x for x in labels if x >= right]
    internal = [x for x in labels if left < x < right]
    phases = {}
    if len(before) >= 2:
        phases["pre"] = (before[-2], before[-1])
    if before and after:
        phases["bridge"] = (before[-1], after[0])
    if len(after) >= 2:
        phases["post"] = (after[0], after[1])
    if before and len(after) >= 2:
        phases["combined"] = (before[-1], after[1])
    return phases, internal


def histogram(values):
    return {str(k): n for k, n in sorted(Counter(values).items())}


def stats(seq):
    result = dict(n=len(seq))
    if len(seq) >= 2:
        result["positive"] = sum(x > 0 for x in seq)
        result["negative"] = sum(x < 0 for x in seq)
    if len(seq) >= 3:
        result.update(mean=round(mean(seq), 7), median=round(median(seq), 7))
    return result


def summary(rows):
    out = dict(n=len(rows), lengths=histogram(r["days"] for r in rows))
    if len(rows) >= 2:
        out["D_up_U_down"] = sum(r["D"] > 0 > r["U"] for r in rows)
        out["D_up_T_up"] = sum(r["D"] > 0 and r["T"] > 0 for r in rows)
        out["changes"] = {k: stats([r[k] for r in rows]) for k in SERIES}
        out["per7"] = {k: stats([r["rate_"+k] for r in rows]) for k in SERIES}
    return out


def classify(rows, field):
    return {f"H{h}_{field}{l}": summary([r for r in rows if r["H"] == h and r[field] == l])
            for h in (0, 1) for l in (0, 1)}


def strata(rows):
    groups = {}
    for g in GROUPS:
        seq = [r for r in rows if g == "all" or r["part"] == g]
        regular = [r for r in seq if not r["H"] and r["days"] == 7]
        groups[g] = dict(n=len(seq), unknown=summary([r for r in seq if not r["known"]]),
                         by_duration=classify(seq, "L"), by_week=classify(seq, "omitted"),
                         ordinary7=summary(regular),
                         no_calendar_holiday7=summary([r for r in regular if not r["holiday"]]),
                         shorter_holiday=summary([r for r in seq if not r["H"] and r["holiday"]]),
                         over7_shift=summary([r for r in seq if r["L"] and not r["omitted"]]),
                         actual_inside=sum(r["close_on_label"] == 1 for r in seq))
    return groups


def controls(labels, data, durations, days, closures, holidays):
    pool = defaultdict(list)
    for a in labels:
        for span in sorted(durations):
            b = a + timedelta(days=span)
            if b not in data:
                continue
            f = flags(a, b, days, closures, holidays)
            if f["H"] != 0:
                continue
            inside = [d for d in labels if a < d < b]
            midpoint = span == 14 and inside == [a + WEEK]
            item = dict(**change(a, b, data), interior=len(inside), two7=int(midpoint),
                        adjacent7=int(span == 7 and not inside))
            if midpoint:
                for k in SERIES:
                    close(change(a, a+WEEK, data)[k]+change(a+WEEK, b, data)[k], item[k])
            pool[span].append(item)
    return pool


def contrasts(group, key):
    z = []
    for e in group:
        if "pre" not in e or "bridge" not in e or "post" not in e:
            continue
        p, b, r = e["pre"][key], e["bridge"][key], e["post"][key]
        z.append((p, b, r))
    if len(z) < 2:
        return dict(n=len(z))
    return dict(n=len(z), pre_up_bridge_down=sum(p > 0 > b for p, b, _ in z),
                bridge_up_post_down=sum(b > 0 > r for _, b, r in z),
                pre_up_post_down=sum(p > 0 > r for p, _, r in z),
                pre_and_bridge_up=sum(min(p, b) > 0 for p, b, _ in z),
                pre_or_bridge_up=sum(max(p, b) > 0 for p, b, _ in z),
                pre_less_bridge=stats([p-b for p, b, _ in z]),
                bridge_less_post=stats([b-r for _, b, r in z]))


def matched(seq, field):
    return {k: stats([r[field+k] for r in seq if r[field+k] is not None]) for k in SERIES}


def events(data, days, closures, holidays):
    labels = sorted(data)
    timeline, by_event, windows = [], [], []
    for left, right in closures:
        phases, mid = phase_dates(labels, left, right)
        p, r = phases.get("bridge", (None, None))
        part = "unknown" if p is None else "inside" if p >= SPLIT else "earlier"
        title = "|".join(sorted({v for k, v in holidays.items() if left < k < right}))
        record = dict(part=part, holiday=title, last=str(left), reopened=str(right),
                      trade_gap=(right-left).days, pre=str(p) if p else "", first=str(r) if r else "",
                      interim=[str(x) for x in mid], duration=(r-p).days if p and r else None,
                      lead=(left-p).days if p else None, lag=(r-right).days if r else None,
                      complete=len(phases) == 4, stale=(left-p) > WEEK if p else None)
        timeline.append(record)
        block = {}
        for stage, (a, b) in phases.items():
            f = flags(a, b, days, closures, holidays)
            observed = [d for d in labels if a <= d <= b]
            missing = any(flags(x, y, days, closures, holidays)["omitted"]
                          for x, y in zip(observed, observed[1:]))
            item = dict(last=str(left), part=part, stage=stage, known=f["known"], H=f["H"],
                        omitted=int(missing), interim=len(mid), **change(a, b, data))
            if f["known"]:
                block[stage] = item
            windows.append(item)
        by_event.append(block)

    spans = sorted({7, 14, *(z["days"] for z in windows)})
    pool = controls(labels, data, spans, days, closures, holidays)
    two7 = [z for z in pool[14] if z["two7"]]
    adjacent = [z for z in pool[7] if z["adjacent7"]]
    for z in windows:
        compare = dict(equal=pool[z["days"]], reference=adjacent, middle=two7 if z["days"] == 14 else [])
        for key, subset in compare.items():
            z[key+"_n"] = len(subset)
            prefix = "rate_" if key == "reference" else ""
            for k in SERIES:
                z[key+"_"+k] = (z[prefix+k] - median(x[k] for x in subset)
                                if z["known"] and len(subset) >= 3 else None)
    verdict = {}
    for g in GROUPS:
        seq = [z for z in windows if z["known"] and (g == "all" or z["part"] == g)]
        collection = [block for t, block in zip(timeline, by_event) if g == "all" or t["part"] == g]
        item = {}
        for key in PHASES:
            group = [z for z in seq if z["stage"] == key]
            item[key] = dict(**summary(group), excess_equal=matched(group, "equal_"),
                             per7_excess=matched(group, "reference_"),
                             exact7=summary([r for r in group if r["days"] == 7]))
        bridges = [z for z in seq if z["stage"] == "bridge"]
        item["bridge_two7_excess"] = matched(bridges, "middle_")
        item["bridge_no_omission"] = summary([z for z in bridges if not z["omitted"]])
        item["bridge_empty_week"] = summary([z for z in bridges if z["omitted"]])
        item["trajectories"] = {k: contrasts(collection, "rate_"+k) for k in SERIES}
        verdict[g] = item
    checks = {str(k): summary(pool[k]) for k in spans}
    checks["midpoint"] = summary(two7)
    checks["adjacent"] = summary(adjacent)
    return dict(timeline=timeline, results=verdict, comparisons=checks), windows, [
        x for k in spans for x in pool[k]]


def public_groups(groups, audit):
    """Release only the cells needed in #374. Never subtract overlapping means.

    The original design fixes the computations. These stricter publication
    limits apply after those computations and do not change the private rows.
    """
    def counts(item):
        return dict(n=item["n"], lengths=item["lengths"])

    def signs(z):
        return {k: z[k] for k in ("n", "positive", "negative") if k == "n" or z["n"] >= 4}

    def movement(item, keys="D"):
        part = counts(item)
        if part["n"] >= 4:
            part["changes"] = {k: signs(item["changes"][k]) for k in keys}
        return part

    strata_out = {}
    for g, group in groups.items():
        z = dict(n=group["n"], actual_inside=group["actual_inside"])
        for key in ("unknown", "ordinary7", "no_calendar_holiday7", "shorter_holiday", "over7_shift"):
            z[key] = movement(group[key]) if g == "all" and key == "ordinary7" else counts(group[key])
        for key in ("by_duration", "by_week"):
            z[key] = {k: (movement(v, "DUTA") if g == "all" and key == "by_week" else counts(v))
                      for k, v in group[key].items()}
        strata_out[g] = z
    results = {}
    for g, group in audit["results"].items():
        z = {}
        for stage in PHASES:
            item = group[stage]
            if g == "all" and stage in ("pre", "bridge", "post"):
                require(item["n"] == 8, "Check full-sample disclosure before changing event count")
                row = movement(item, "DUTA")
                row["per7"] = {k: dict(n=8, median=round(item["per7"][k]["median"], 2))
                               for k in "DUTA"}
                if stage == "pre":
                    row.update(D_up_U_down=item["D_up_U_down"], D_up_T_up=item["D_up_T_up"],
                               per7_excess={"D": signs(item["per7_excess"]["D"])})
                if stage in ("pre", "bridge"):
                    row["excess_equal"] = {"D": signs(item["excess_equal"]["D"])}
                z[stage] = row
            else:
                z[stage] = movement(item) if stage == "pre" else counts(item)
        t = group["trajectories"]["D"]
        require(t["n"] >= 4, "Insufficient complete events")
        z["trajectories"] = {"D": {k: t[k] for k in ("n", "pre_up_bridge_down")}}
        if g == "all":
            for key in ("bridge_no_omission", "bridge_empty_week"):
                z[key] = movement(group[key])
            z["bridge_two7_excess"] = {"D": signs(group["bridge_two7_excess"]["D"])}
        results[g] = z
    controls = {k: movement(v) if k == "midpoint" else counts(v)
                for k, v in audit["comparisons"].items()}
    return strata_out, dict(timeline=audit["timeline"], results=results, comparisons=controls)


def compute(study):
    home = study / "第一阶段_产业依据与方程检验/研究复核"
    days = calendar(study, home)
    holidays, links = notices(study)
    data = levels(home)
    labels = sorted(data)
    closures = gaps(days, labels)
    pairs = []
    for a, b in zip(labels, labels[1:]):
        f = flags(a, b, days, closures, holidays)
        r = change(a, b, data)
        pairs.append(dict(**f, part="inside" if a >= SPLIT else "earlier",
                          **{k: v for k, v in r.items() if k != "days"}))
    audit, windows, clean = events(data, days, closures, holidays)
    totals = dict(labels=len(labels), intervals=len(pairs), span=RULE["sample"],
                  stock_rounding=histogram(d["gap"] for d in data.values()),
                  first_trade=str(days[0]), last_trade=str(days[-1]),
                  trades_in_sample=sum(labels[0] <= x <= labels[-1] for x in days),
                  holiday_on_trade=sum(x in holidays for x in days),
                  prelisting_labels=sum(k < days[0] for k in labels),
                  elapsed=histogram(z["days"] for z in pairs),
                  weekly_empty=sum(z["omitted"] for z in pairs),
                  no_long_empty_week=sum(z["omitted"] and z["H"] == 0 for z in pairs),
                  actual_during_gap=sum(z["close_on_label"] == 1 for z in pairs),
                  trade_closures=len(closures), holiday_unmatched=sum(not t["holiday"] for t in audit["timeline"]))
    public_strata, public_events = public_groups(strata(pairs), audit)
    result = dict(rule=RULE["id"], sha256_lf=fingerprints(FILES), circulars=links,
                  disclosure="Counts, selected signs (n>=4), pooled eight-event per-7-day medians at 2 decimals only",
                  coverage=totals, strata=public_strata, events=public_events)
    return result, {"pairs.csv": pairs, "windows.csv": windows, "comparisons.csv": clean}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--public", action="store_true")
    args = parser.parse_args()
    report, tables = compute(args.study)
    result = finish(private_directory(args.out), report, tables)
    if args.public:
        write_json(OUT, result)
    else:
        require(result == read(OUT), "Archive replay differs")
    print(json.dumps(report["coverage"], ensure_ascii=False))


if __name__ == "__main__":
    main()
