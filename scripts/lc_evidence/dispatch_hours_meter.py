"""#905. Accounting conditions given a reported monthly material-use measure."""
import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path

from . import dispatch_hours_demand as demand, dispatch_hours_pickup as pickup
from . import dispatch_hours_units as units
from .record import ROOT, VERIFY, digest, fingerprints, read, require, rows, write_json

REG = ROOT/"references/lc_evidence_dispatch_hours_meter_20261230.json"
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*demand.FILES, demand.PUBLIC, *pickup.FILES, pickup.PUBLIC,
                            units.REG, units.PUBLIC, Path(units.__file__).resolve(),
                            REG, Path(__file__).resolve(),
                            ROOT/"docs/905_lc_dispatch_hours_meter.md",
                            ROOT/"tests/test_lc_dispatch_hours_meter.py"]))

H = Decimal(".5")
ZERO = Decimal(0)
ONE = Decimal(1)
RETENTIONS = (ONE, Decimal(".99"))
TRADES = ("zero", "bounded", "gross")
FOCUS = ("2025-09", "2025-10", "2025-11", "2025-12")


def increment(q, m, x, use, trade):
    lq, uq = q
    lm, um = m
    lx, ux = x
    lu, uu = use
    if trade == "zero":
        return lq-uu, uq-lu
    if trade == "bounded":
        return lq-uu-ux, uq-lu+um
    assert trade == "gross"
    return lq-uu+lm-ux, uq-lu+um-lx


def level(v, h, wide):
    v = Decimal(str(v))
    h = Decimal(str(h)) if wide else ZERO
    assert v >= h >= 0
    return v-h, v+h


def reaches(stock, increments, a):
    """Exact forward interval intersection for continuous scalar states."""
    lo, hi = stock[0]
    for (left, right), (dx, dy) in zip(stock[1:], increments, strict=True):
        lo, hi = max(left, a*lo+dx), min(right, a*hi+dy)
        if lo > hi:
            return False
    return True


def spans(stock, increments, a):
    """Independently eliminate each intermediate stock via all subintervals."""
    drop, add = [], []
    for i, (lo, hi) in enumerate(stock[:-1]):
        weight = ZERO
        for j in range(i+1, len(stock)):
            dx, dy = increments[j-1]
            weight = a*weight+ONE
            lo, hi = a*lo+dx, a*hi+dy
            drop.append(((lo-stock[j][1])/weight, i, j))
            add.append(((stock[j][0]-hi)/weight, i, j))
    return max(drop), max(add)


def check(rows, consumption, a, trade, wide, dates):
    stock, flow = [], []
    for j, row in enumerate(rows):
        stock.append(level(row["stock"], row["stock_h"], wide))
        if j == 0:
            continue
        use, radius = consumption[j-1]
        flow.append(increment(
            level(*row["q"], wide), level(*row["m"], wide),
            level(*row["x"], wide), level(use, radius, wide), trade
        ))
    x, y = spans(stock, flow, a)
    ok = reaches(stock, flow, a)
    assert ok == (x[0] <= 0 and y[0] <= 0)
    sign = ("fits" if ok else "mixed" if x[0] > 0 and y[0] > 0
            else "extra_drain" if x[0] > 0 else "extra_inflow")
    return dict(ok=ok, sign=sign, minimum_free_adjustment_t=str(max(ZERO, x[0], y[0])),
                drain_span=[dates[x[1]+1], dates[x[2]]], drain_bound_t=str(x[0]),
                inflow_span=[dates[y[1]+1], dates[y[2]]], inflow_bound_t=str(y[0]))


def overlap(prints, dates):
    return sorted(set.intersection(*(prints[d] for d in dates)))


def period_count(m):
    y, m = map(int, m.split("-"))
    return 12*y+m


def contiguous(dates):
    return all(period_count(v)-period_count(u) == 1 for u, v in zip(dates, dates[1:]))


def five_rows(panel, dates, scope, use_id):
    rows = []
    for d in dates:
        p = panel[d]
        rows.append(dict(stock=p["T"] if scope == "five_three" else p["R"]+p["C"],
                         stock_h=3*H if scope == "five_three" else 2*H,
                         q=(p["Q"], H), m=(p["M"], H), x=(p["X"], H)))
    use = None if use_id == "national" else [(panel[d][use_id], H) for d in dates[1:]]
    return rows, use


def two_rows(stock, panel, customs, dates):
    rows = []
    for i, d in enumerate(dates):
        s = stock[d]
        lo, hi = map(lambda v: Decimal(str(v)), panel[d]["all"])
        m = x = (ZERO, ZERO)
        if i:
            m, x = ((customs[d].main[k].point, customs[d].main[k].half)
                    for k in ("import", "export"))
        rows.append(dict(stock=s["refinery_t"]+s["downstream_t"], stock_h=2*H,
                         q=((lo+hi)/2, (hi-lo)/2), m=m, x=x))
    return rows, None


def make_groups(mseries, days, all_natural):
    for span in (1, 2):
        for i in range(len(days)-span+1):
            target = days[i:i+span]
            first = mseries.index(target[0])
            assert first > 0
            dates = [mseries[first-1], *target]
            if contiguous(dates):
                yield "clock_outside" if all_natural else "original_target", dates


def source_table(lab, edition, seal, files):
    _, core, _, _ = demand.clocks(files, edition)
    verified = {**{r['date']: r for r in rows(files['prior'])}, **core}
    clock = {r["month"]: r for r in rows(seal["use_clock.csv"])}
    require(set(clock) == set(verified) and len(clock) == 33
            and sum(r["quality"] == "strict" for r in clock.values()) == 18
            and all(int(r["use_t"]) == int(verified[d]["value"])
                    and r["quality"] == verified[d]["quality"]
                    and r["publication"] == verified[d]["published"] for d, r in clock.items()),
            "Re-extracted observations, publication dates and source quality")
    main = [d for d, r in clock.items() if r["target"] == "True"]
    require(main == [m for pair in demand.PERIODS.values() for m in demand.months(*pair)],
            "No change to target dates or exclusions")
    printed, stock, panel, customs = pickup.panels(lab, edition)
    versions = [v["cover"] for v in read(pickup.table.REG)["reports"]]
    prints = {d: {r["sha256"] for r in s["prints"]} for d, s in stock.items()}
    return clock, main, printed, stock, panel, customs, versions, prints


def run(inputs):
    clock, main, printed, stock, panel, customs, versions, prints = inputs
    # Omit already enumerated original groups from the supplementary calendar.
    groups = list(make_groups(list(stock), main, False))
    seen = {tuple(dates) for _, dates in groups}
    groups += [(g, d) for g, d in make_groups(list(stock), list(clock), True) if tuple(d) not in seen]
    detail = []
    prior_741 = {}
    for outside, dates in groups:
        first = dates[1]
        strict = all(clock[d]["quality"] == "strict" for d in dates[1:])
        meta = dict(calendar=outside, opening=dates[0], first=first, last=dates[-1], duration=len(dates)-1,
                    quality="strict" if strict else "flagged",
                    focus=outside == "original_target" and first in FOCUS and len(dates) == 3)
        use = [(Decimal(clock[d]["use_t"]), H) for d in dates[1:]]
        eligible = [i for i, p in enumerate(printed) if all(d in p for d in dates)]
        combos = []
        for i in eligible:
            for scope in ("five_two", "five_three"):
                for use_id in ("national", "D", "B"):
                    obs, alt_use = five_rows(printed[i], dates, scope, use_id)
                    combos.append((scope, versions[i], i == eligible[-1], True, [], use_id, obs, alt_use or use))
        if all(d in panel for d in dates) and all(d in customs for d in dates[1:]):
            obs, _ = two_rows(stock, panel, customs, dates)
            shared = overlap(prints, dates)
            combos.append(("two_sources", "893", True, bool(shared), shared, "national", obs, use))
        if (len(dates) == 3 and dates[0] >= "2025-01" and dates[-1] <= "2025-12"
                and 1 in eligible and 2 in eligible):
            got = []
            for i in [1, 2]:
                x, u = five_rows(printed[i], dates, "five_three", "D")
                lhs = sum(increment(*[level(*row[k], False) for k in ("q","m","x")],
                                    level(*use_, False), "gross")[0]
                          for row, use_ in zip(x[1:], u, strict=True))
                lhs += x[0]["stock"]-x[-1]["stock"]
                _, expected = pickup.table.balance(printed[i], first)
                assert lhs == expected
                got.append((lhs > 0)-(lhs < 0))
            prior_741[first] = got
        for scope, version, latest, same, shared, use_id, obs, u in combos:
            for a in RETENTIONS:
                for mode in TRADES:
                    for wide in (False, True):
                        result = check(obs, u, a, mode, wide, dates)
                        detail.append(dict(meta, scope=scope, edition=version, latest=latest, same_print=same,
                                           stock_shared=shared, use=use_id, retention=str(a), trade=mode,
                                           precision="printed" if wide else "center", **result))
    assert len(prior_741) == 10 and sum(x*y == -1 for x,y in prior_741.values()) == 7
    return detail, prior_741


def long_runs(inputs):
    clock, main, printed, stock, panel, customs, versions, prints = inputs
    general = {}
    result = []
    dates = list(stock)
    for tag, cohort in (("early", main[:8]), ("later", main[8:])):
        for quality in ("all", "strict"):
            take = [m for m in cohort if quality == "all" or clock[m]["quality"] == "strict"]
            by_scope = {}
            for source, issues in (("five", zip(versions, printed)), ("two", [("893", None)])):
                candidates = set()
                for issue, report in issues:
                    available = set()
                    for day in take:
                        pair = dates[dates.index(day)-1:dates.index(day)+1]
                        valid = all(d in report for d in pair) if report is not None else all(
                            d in panel for d in pair) and day in customs and bool(overlap(prints, pair))
                        if valid:
                            available.add(day)
                    for ix, start in enumerate(take):
                        if start not in available:
                            continue
                        block = [start]
                        for day in take[ix+1:]:
                            if day not in available or not contiguous([block[-1], day]):
                                break
                            prior = dates[dates.index(start)-1]
                            if report is None and not overlap(prints, [prior, *block, day]):
                                break
                            block.append(day)
                        candidates.add((tuple(block), issue))
                maximal = sorted({cs for cs, _ in candidates
                                  if not any(set(cs)<set(ds) for ds, _ in candidates)})
                by_scope[source] = [list(m) for m in maximal]
                for m in maximal:
                    span = [dates[dates.index(m[0])-1], *m]
                    u = [(Decimal(clock[d]["use_t"]), H) for d in m]
                    editions = sorted(edition for cs, edition in candidates if cs==m)
                    for issue in editions:
                        for scope in ("five_two", "five_three") if source == "five" else ("two_sources",):
                            if source == "five":
                                obs, _ = five_rows(printed[versions.index(issue)], span, scope, "national")
                            else:
                                obs, _ = two_rows(stock, panel, customs, span)
                            for a in RETENTIONS:
                                outcome = check(obs,u,a,"bounded",True,span)
                                result.append(dict(cohort=tag, quality=quality, issue=issue,
                                                   shared=[] if source=="five" else overlap(prints,span),
                                                   scope=scope, first=m[0], last=m[-1], n=len(m),
                                                   retention=str(a), **outcome))
            general[f"{tag}/{quality}"] = by_scope
    return general, result



SCOPES = ("five_two", "two_sources", "five_three")
SIGNS = ("fits", "extra_inflow", "extra_drain", "mixed")
SIZES = {"five_two": ((18, 13, 18), (16, 10, 16)),
         "two_sources": ((17, 12, 16), (15, 10, 14)),
         "five_three": ((18, 13, 18), (16, 10, 16))}


def select(detail, **conditions):
    return [r for r in detail if all(r[k] == v for k, v in conditions.items())]


def counts(part):
    got = Counter(row["sign"] for row in part)
    return [got[s] for s in SIGNS]


def summarize(detail, extended, benchmark):
    out = dict(original={}, outside={}, focus={}, common=[], estimate={}, longest={},
               prior_revision_flips=sum(x*y == -1 for x, y in benchmark.values()))
    pref = select(detail, latest=True, use="national", precision="printed")
    original = select(pref, calendar="original_target")
    for scope in SCOPES:
        for a in RETENTIONS:
            arm = f"{scope}/{a}"
            group = select(original, scope=scope, retention=str(a))
            for duration in (1, 2):
                label = f"{arm}/{duration}"
                variants = {}
                for mode in TRADES:
                    part = select(group, duration=duration, trade=mode)
                    variants[mode] = [counts(part), counts(select(part, quality="strict")),
                                      counts(select(part, same_print=True))]
                out["original"][label] = variants
                external = select(pref, calendar="clock_outside", scope=scope, retention=str(a),
                                  duration=duration, trade="bounded")
                out["outside"][label] = [counts(external), counts(select(external, quality="strict"))]
            f = select(group, focus=True, trade="bounded")
            require(len(f) == 4 and all(r["same_print"] and r["quality"] == "strict" for r in f),
                    "Fixed four common-print strictly dated focus windows")
            out["focus"][arm] = counts(f)
            longest = select(extended, scope=scope, retention=str(a), cohort="later", quality="strict")
            require(len(longest) == 1 and longest[0]["n"] == 10, "Complete late strict run")
            out["longest"][arm] = [longest[0]["n"], longest[0]["sign"]]
    for a in RETENTIONS:
        one, two = ({r["first"]: r for r in select(original, scope=source, retention=str(a),
                                                  duration=2, trade="bounded")}
                    for source in SCOPES[:2])
        shared = sorted(set(one) & set(two))
        strict = [d for d in shared if one[d]["quality"] == two[d]["quality"] == "strict"]
        out["common"].append([len(shared), len(strict),
                              sum(one[d]["ok"] and two[d]["ok"] for d in shared),
                              sum(one[d]["ok"] != two[d]["ok"] for d in shared)])
    for issue in ("2026-02-23", "2026-05-23"):
        for scope in ("five_two", "five_three"):
            for a in RETENTIONS:
                group = select(detail, focus=True, precision="printed", retention=str(a),
                               trade="bounded", scope=scope, edition=issue)
                out["estimate"][f"{issue}/{scope}/{a}"] = [counts(select(group, use=u)) for u in ("D","B")]
    return out


def clean_compare(detail):
    fields = ("calendar","opening","first","last","scope","edition","use","retention","trade")
    modes = [{tuple(r[k] for k in fields): r["sign"] for r in select(detail, precision=m)}
             for m in ("center","printed")]
    require(len(detail) == sum(map(len, modes)) and modes[0] == modes[1],
            "No qualitative classification depends on print rounding")


def old_focus(lab, edition):
    source = lab/"结构续验_20261230"/"同单位"/f"{edition}.json"
    require(digest(source) == read(units.REG)["proof"], "Original #902 edition unchanged")
    saved = read(source)
    for month in FOCUS:
        for scope in pickup.MAIN:
            row = saved[f"{month}_{scope}"]["printed"]
            require(row["hits"]["prod_band"] > 0 and not row["hits"]["band"]
                    and min(lo for lo, _ in row["union"]) > 1,
                    "Focus selected on #902 material diagnostics and direction")
    return len(FOCUS)


def provenance():
    spec = read(REG)
    require(spec["id"] == 905 and tuple(spec["focus_starts"]) == FOCUS
            and spec["retention"] == [str(a) for a in RETENTIONS] and tuple(spec["trade"]) == TRADES,
            "Registered categories")
    return canonical(fingerprints(FILES))


def canonical(obj):
    return sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode("utf8")).hexdigest()


def compute(lab):
    lab = lab.resolve(strict=True)
    require(not lab.is_relative_to(ROOT), "Licensed archive stays outside the research tree")
    source, spec = provenance(), read(REG)
    demand.verify(read(demand.PUBLIC))
    units.verify(read(units.PUBLIC))
    seal, files = demand.sealed(lab, read(demand.REG))
    require(digest(seal["use_clock.csv"]) == spec["private"]["clock"], "Original use-clock extraction")
    plan = seal["use_clock.csv"].parent.parent/"耗用对照"/"登记.md"
    require(digest(plan) == spec["private"]["registration"], "Frozen private design")
    editions = []
    for ed in "AB":
        inputs = source_table(lab, ed, seal, files)
        detail, benchmark = run(inputs)
        shapes, extended = long_runs(inputs)
        clean_compare(detail)
        editions.append((detail, benchmark, shapes, extended, old_focus(lab, ed)))
    require(editions[0] == editions[1] and source == provenance(), "Equal dual archives and stable sources")
    detail, benchmark, _, extended, prior = editions[0]
    aggregate = summarize(detail, extended, benchmark)
    return dict(id=905, source=source, private=canonical(editions[0]), editions=2, model_solves=0,
                prior_model_low=prior, aggregate=aggregate, aggregate_sha256=canonical(aggregate))


def verify(result):
    require(set(result) == {"id","source","private","editions","model_solves","prior_model_low","aggregate","aggregate_sha256"}
            and result["id"] == 905 and result["source"] == provenance()
            and len(bytes.fromhex(result["private"])) == 32 and result["editions"] == 2
            and result["model_solves"] == 0 and result["prior_model_low"] == 4, "Public receipt and inputs")
    a = result["aggregate"]
    require(result["aggregate_sha256"] == canonical(a), "Aggregate fingerprint")
    require(set(a) == {"focus","common","estimate","longest","original","outside","prior_revision_flips"}
            and a["prior_revision_flips"] == 7 and a["common"] == [[13,10,5,0]]*2,
            "Known #741 signed revision and paired calendar")
    arms = [f"{s}/{r}" for s in SCOPES for r in RETENTIONS]
    require(set(a["focus"]) == set(a["longest"]) == set(arms), "Report each loss case and each scope")
    require(set(a["outside"]) == set(a["original"]) == {f"{s}/{p}" for s in arms for p in (1,2)},
            "Single, consecutive double and supplementary samples")
    expect_focus = [[2,2,0,0]]*4 + [[4,0,0,0],[2,2,0,0]]
    require([a["focus"][k] for k in arms] == expect_focus, "Verified four-window partitions")

    def partition(row, n):
        return (len(row) == len(SIGNS) and sum(row) == n
                and all(type(k) is int and 0 <= k <= n for k in row))

    for scope in SCOPES:
        for a0 in RETENTIONS:
            arm = f"{scope}/{a0}"
            require(a["longest"][arm] == [10,"extra_inflow"], "Late strict long-run direction")
            for duration, ns in enumerate(SIZES[scope], start=1):
                label = f"{arm}/{duration}"
                group = a["original"][label]
                require(set(group) == set(TRADES) and all(len(rs) == 3 for rs in group.values()),
                        "Zero, bounded and full reported trade")
                for trade, rs in group.items():
                    require(all(partition(r,n) and (trade == "bounded" or r[0] == 0)
                                for r,n in zip(rs,ns,strict=True)), "Nested original coverage counts")
                external = a["outside"][label]
                require(len(external) == 2 and all(partition(r,sum(r)) for r in external)
                        and sum(external[1]) <= sum(external[0]) <= 3, "Supplementary coverage counts")
    require(set(a["estimate"]) == {f"{v}/{s}/{r}" for v in ("2026-02-23","2026-05-23")
                                  for s in ("five_two","five_three") for r in RETENTIONS},
            "Keep the two vintages of Minmetals estimates separate")
    for key, rs in a["estimate"].items():
        n = 3 if key.startswith("2026-02") else 4
        require(len(rs) == 2 and all(partition(r,n) for r in rs), "Battery and total scope estimates")
    return {key: a["focus"][key][0] for key in arms}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    require(args.lab is not None or not args.publish, "Two real source editions required")
    result = compute(args.lab) if args.lab else read(PUBLIC)
    counts = verify(result)
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC, result)
    elif args.lab and PUBLIC.exists():
        require(read(PUBLIC) == result, "Do not overwrite the signed release")
    print("Validated #905", counts)


if __name__ == "__main__":
    main()

