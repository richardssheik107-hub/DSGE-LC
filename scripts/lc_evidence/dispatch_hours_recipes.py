"""#913. Test fixed raw-material coefficients without inferring monthly firm costs."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations, pairwise
import json
from math import isfinite, log
from pathlib import Path
from statistics import fmean

from . import dispatch_industry_archive as archive, emp_inputs_panel as inp
from .record import ROOT, VERIFY, digest, doc, fingerprints, measurement, mapped, months, read, require, rows, write_json


REG = ROOT / "references/lc_evidence_dispatch_hours_recipes_20261230.json"
PUBLIC = VERIFY / REG.name
FILES = [REG, Path(__file__).resolve(), ROOT / "tests/test_lc_dispatch_hours_recipes.py",
         ROOT / "docs/913_lc_dispatch_hours_recipes.md", *archive.FILES, *inp.FILES, doc("measurement")]
BLOCKS = {"history": ("2022-11", "2024-07"), "first": ("2024-08", "2025-03"),
          "last": ("2025-05", "2026-06")}
PLAN = read(REG)


def canonical(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def design():
    require(digest(REG, True) == "8821649a7f283738180449b3601a8389fb8e7b254fb12ae634c36b0e98120671"
            and PLAN["blocks"] == {k: list(v) for k, v in BLOCKS.items()}
            and PLAN["end"] == archive.COST[-1], "Frozen specification")


def feasible(planes, xmax, ymax):
    """Eliminate y by all lower/upper pairs, then intersect inequalities for x."""
    require(min(xmax, ymax) >= 0 and isfinite(xmax+ymax), "Finite nonnegative box")
    upper, lower, linear = [(0., 1., ymax)], [(0., -1., 0.)], []
    for a, b, c in planes:
        require(all(map(isfinite, (a, b, c))), "Finite half-spaces")
        if b == 0:
            linear.append((a, c))
        else:
            (upper if b > 0 else lower).append((a, b, c))
    lo, hi = 0., xmax
    for a, b, c in lower:
        for i, j, k in upper:
            linear.append((j*a-b*i, j*c-b*k))
    for w, z in linear:
        if w == 0 and z < 0:
            return False
        if w > 0:
            hi = min(hi, z/w)
        elif w < 0:
            lo = max(lo, z/w)
    return lo <= hi + 1.e-12


def minus(a, b):
    return (a[0]-b[1], a[1]-b[0])


def change(x, y, logs):
    """Intervals for two price changes and the change of the route cost gap."""
    if logs:
        delta = [(log(yl/xh), log(yh/xl)) for (xl, xh), (yl, yh) in zip(x, y, strict=True)]
    else:
        delta = [minus(v, u) for u, v in zip(x, y, strict=True)]
    return delta[0], delta[1], minus(delta[2], delta[3])


def limits(panel, logs):
    if logs:
        return (1., 1.)
    return tuple(min(r[j+2][1]/r[j][0] for r in panel) for j in (0, 1))


def constraints(panel, logs):
    eps = 1.e-12 if logs else 1.e-7
    for x, y in combinations(panel, 2):
        (al, ah), (bl, bh), (rl, rh) = change(x, y, logs)
        yield (al, -bh, rh+eps)
        yield (-ah, bl, -rl+eps)


def check_block(panel):
    """Use all levels jointly. The shared elasticity is the diagonal of the rectangle."""
    require(len(panel) >= 2, "Insufficient changes")
    logs = list(constraints(panel, True))
    common = [(a+b, 0., c) for a, b, c in logs]
    misses = free = opposite = local = 0
    for x, y in pairwise(panel):
        a, b, r = change(x, y, True)
        l, h = minus(a, b)
        opposite += int((l > 0 and r[1] < 0) or (h < 0 and r[0] > 0))
        misses += int(r[1] < min(l, 0)-1.e-12 or r[0] > max(h, 0)+1.e-12)
        free += int(r[1] < min(a[0], 0)-max(b[1], 0)-1.e-11 or
                    r[0] > max(a[1], 0)-min(b[0], 0)+1.e-11)
        local += int(not feasible(constraints([x, y], False), *limits([x, y], False)))
    return dict(changes=len(panel)-1, fixed=feasible(constraints(panel, False), *limits(panel, False)),
                local_rejections=local, separate=feasible(logs, 1., 1.), flexible_rejections=free,
                shared=feasible(common, 1., 0.), shared_rejections=misses, opposite=opposite)


def timing(seq, lag):
    """Both clocks drop the first *level*. Only the SC6 quote is dated differently."""
    require(len(seq) >= 3 and lag in (0, 1), "Matched lag test")
    panel = [(seq[i-lag][0], *seq[i][1:]) for i in range(1, len(seq))]
    bad = 0
    for x, y in pairwise(panel):
        p, c = minus(y[0], x[0]), minus(y[2], x[2])
        bad += int((p[0] > 0 and c[1] < 0) or (p[1] < 0 and c[0] > 0))
    return dict(changes=len(panel)-1, fixed=feasible(constraints(panel, False), *limits(panel, False)),
                sc_opposite=bad)


def box(sample, radius):
    """Same-day product bounds, averaged only after currency conversion."""
    require(sample and radius in (1, 4) and all(len(r) == 5 and
            all(isfinite(x) and x > 0 for x in r) for r in sample), "Complete data")
    def combine(s):
        return [fmean(col) for col in zip(*[((p+s)*(f+s*.00005), m+s, a+s, b+s)
                                           for p, f, m, a, b in sample])]
    require(all(min(p, m, a, b) > radius and f > .00005*radius for p, f, m, a, b in sample),
            "Strictly positive intervals")
    return tuple(zip(combine(-radius), combine(radius), strict=True))


def dated(group, day):
    prior = [k for k in group if k < day and day[:7] == k[:7]]
    require(prior and max(group) >= day and max(group)[:7] == day[:7], "Strict chronology")
    return max(prior)


def read_market(folder):
    from scripts import verify_core_workbooks as v
    from scripts.prepare_cost_proxy import read_workbook
    source = read(inp.COST_META)["source"]
    target = folder / source["file"]
    raw, receipt = read_workbook(target)
    require(receipt == source, "SMM cost definitions and checksum")
    costs = [mapped([r for r in raw if r["route"] == key and r["cost"]
                     and r["date"][:7] in archive.COST], "date")
             for key in ("spodumene", "lepidolite")]
    fx = "usd_cny_cfets_pbc_daily.csv"
    checksum = next(r["sha256"] for r in read(inp.FX_META)["normalized_files"]
                    if Path(r["path"]).name == fx)
    rates = mapped(rows(inp.FX / fx, checksum), "date")
    workbook, proof = v.load_source(target, "smm")
    quotes = {}
    try:
        sheet = workbook[v.PRICE_SHEET]
        require(proof == read(inp.CORE_META)["sources"]["smm"]
                and sheet["F3"].value == "锂辉石精矿（6%,CIF中国,美元/吨）"
                and sheet["S3"].value == "锂云母 （Li2O:2.0%-2.5%,元/吨）", "Grades and units")
        for cells in sheet.iter_rows(min_row=4, max_col=19, values_only=True):
            date = v.observation_date(cells[1])
            if date and date.strftime("%Y-%m") in archive.COST:
                d = date.strftime("%Y-%m-%d")
                require(d not in quotes, "Unique day")
                quotes[d] = (cells[5], float(rates[d]["cny_per_usd"]), cells[18],
                             costs[0][d]["cost"], costs[1][d]["cost"])
    finally:
        workbook.close()
    require(len(quotes) == 711 and all(c.keys() == quotes.keys() for c in costs), "Common dates")
    return quotes


def load(lab, ed, folder):
    study = lab.parents[1]
    store = study / "数据归档_20261227" / ("归档"+ed)
    frozen = lab.parent / "联合窗口补采_20261228" / ("verified"+ed)
    require(ed in ("A", "B") and digest(frozen / "hashes.json") == PLAN["joint"], "Edition")
    checks = read(frozen / "hashes.json")
    core = mapped(rows(frozen / "core.csv", checks["core.csv"]), "month")
    days = {r["month"]: r["price_day"] for r in rows(frozen / "targets.csv", checks["targets.csv"])
            if r["group"] == "frozen"}
    require(list(days) == months(*BLOCKS["first"])+months(*BLOCKS["last"])
            and all(core[m]["day"] == d for m, d in days.items()), "Unchanged 22 months")
    archive.load(study, ed)
    def signed(name):
        return rows(store / name, read(archive.ARCHIVE)["files"][name])
    steel = signed("10_surveys/分工艺即期成本利润.csv")
    pairs = signed("10_surveys/双工艺同日对照.csv")
    require(len(steel) == 42 and len(pairs) == 19 and min(r["统计日"] for r in steel) > max(days.values())
            and min(r["发布时点"][:10] for r in steel) > max(days.values()), "No steel extension")
    cal = mapped(signed("calendar.csv"), "month")
    raw = read_market(folder)
    groups = {}
    for m in archive.COST:
        g = {d: raw[d] for d in sorted(raw) if d.startswith(m)}
        s, f, u, a, b = zip(*g.values())
        actual = dict(sc6_cif_usd_t=fmean(s), sc6_cny_t=fmean(p*r for p, r in zip(s, f, strict=True)),
                      mica_cny_t=fmean(u), cost_spodumene_cny_t=fmean(a), cost_lepidolite_cny_t=fmean(b),
                      sc6_quote_days=len(g), sc6_matched_days=len(g),
                      cost_spodumene_days=len(g), cost_lepidolite_days=len(g))
        require(all(abs(float(cal[m]["inputs_"+k])-y) < 1.e-6 for k, y in actual.items()),
                "Daily inputs reproduce archived levels")
        groups[m] = g
    return groups, days


def compare_legacy(old, label, data, r):
    """Cross-check dates, intervals and all pre-existing decisions, never execute prior code."""
    z = old["report"][label]
    p = z["summary"]
    require(z["levels"] == json.loads(json.dumps(data)) and
            [r[k] for k in ("changes", "shared", "shared_rejections", "separate",
                            "flexible_rejections", "fixed", "local_rejections")] ==
            [p["n"], p["H1_shared"], p["H1_reject"], bool(p["H2_fixed"]),
             p["H2_gap_bp"][0], p["H3_shared"], p["H3_gap_cny"][0]],
            "Independent elimination must match archived clipping")


def benchmark(study, old):
    base = study / "第一阶段_产业依据与方程检验" / "研究复核"
    design_rows = mapped(measurement(base, "安居投入.csv"), "item")
    qty = []
    for item, name in [("矿石干重", "dry_qty"), ("矿石湿重", "wet_qty")]:
        r = design_rows[item]
        q = float(r["annual_qty"])/float(r["annual_product_t"])
        require(q == float(r["qty_per_t"]) == old["coverage"]["benchmarks"][name]
                and r["source"] == "TQ_EIA", "Independent design comparator")
        qty.append(q)
    require(qty[0] < qty[1], "Dry and wet are alternatives")
    return max(qty)


def aggregate(groups, days, old, cap):
    require(old["d10"] == days and old["before"] == {m: dated(groups[m], d)
            for m, d in days.items() if m in groups}, "Historical clocks")
    score, lead, moves = {}, {}, {}
    for w in PLAN["widths"]:
        for key, ends in BLOCKS.items():
            ms = [m for m in months(*ends) if m in groups]
            require(ms == months(ends[0], min(ends[1], PLAN["end"])), "No gap bridging")
            panel = [box(list(groups[m].values()), w) for m in ms]
            label = f"{key}/{w}"
            lead[label] = [timing(panel, shift) for shift in (0, 1)]
            for clock in PLAN["clocks"]:
                if clock == "before" and key == "history":
                    continue
                if clock == "before":
                    panel = [box([groups[m][dated(groups[m], days[m])]], w) for m in ms]
                    finish = [box([groups[m][max(groups[m])]], w) for m in ms]
                    moves[label] = sum(a[2][1] < b[2][0] or a[2][0] > b[2][1]
                                       for a, b in zip(panel, finish, strict=True))
                r = check_block(panel)
                vintage = {"first": "first", "last": "late", "history": "early"}[key]
                how = "mean" if clock == "month" else "before"
                compare_legacy(old, f"{how}_{vintage}_{w}", dict(zip(ms, panel, strict=True)), r)
                a, b = limits(panel, False)
                r["within_design"] = feasible(constraints(panel, False), min(a, cap), b)
                score[f"{clock}/{label}"] = r
    return dict(common_days=sum(map(len, groups.values())), steel_eligible=0,
                sections=score, matched=lead, within=moves)


def replay(lab, folder=None):
    design()
    root = lab / "结构续验_20261230" / "工艺成本_证据"
    require([digest(root / n) for n in ("登记.md", "附核登记.md", "结果.json")] == PLAN["private"],
            "Original private design and outcome untouched")
    old = read(root / "结果.json")
    both = [load(lab, version, folder or lab.parents[3] / "IC-DSGE" / "data") for version in "AB"]
    require(both[0] == both[1], "Independent reconstructions")
    cap = benchmark(lab.parents[1], old)
    a, b = [aggregate(*x, old, cap) for x in both]
    require(a == b, "Aggregates agree")
    return a


def verify(result):
    design()
    require(set(result) == {"id", "sha256_lf", "receipts", "aggregate", "aggregate_sha256"}
            and result["id"] == 913 and result["sha256_lf"] == fingerprints(FILES)
            and result["receipts"] == canonical(PLAN["private"]), "Bound source and prior records")
    a = result["aggregate"]
    require(result["aggregate_sha256"] == canonical(a)
            == "6e22cc7fcae7d12f3b10a161db618f25776399a19830d9dd224e64c4caae522d",
            "Preserve complete aggregate, including contrary results")
    require(a["common_days"] == 711 and a["steel_eligible"] == 0
            and len(a["sections"]) == 10 and len(a["matched"]) == 6 and len(a["within"]) == 4,
            "No extension or omitted block")
    for key, n in (("history", 21), ("first", 8), ("last", 5)):
        for w in PLAN["widths"]:
            label = f"{key}/{w}"
            for clock in PLAN["clocks"]:
                if key == "history" and clock == "before":
                    continue
                r = a["sections"][f"{clock}/{label}"]
                require(r["changes"] == n-1 and not r["shared"] and not r["within_design"]
                        and r["fixed"] == (key == "last" and w == 4), "Qualified exceptions")
                if clock == "month":
                    require(not r["separate"] and not r["flexible_rejections"]
                            and not r["local_rejections"], "Whole block versus local")
                else:
                    require(a["within"][label] == n, "Preserve within-month proxy changes")
            now, lag = a["matched"][label]
            require(now["changes"] == lag["changes"] == n-2 and not lag["fixed"]
                    and 0 <= now["sc_opposite"] <= lag["sc_opposite"] <= n-2, "Both clocks")
    return dict(id=913, covered=13, common_days=a["common_days"],
                lag_misses=sum(a["matched"][f"{k}/4"][1]["sc_opposite"] for k in BLOCKS))


def main():
    parser = ArgumentParser()
    parser.add_argument("--lab", type=Path)
    parser.add_argument("--vendors", type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    require(args.lab or not (args.vendors or args.publish), "Dual archive required")
    if args.lab:
        a = replay(args.lab.resolve(), args.vendors)
        result = dict(id=913, sha256_lf=fingerprints(FILES), receipts=canonical(PLAN["private"]),
                      aggregate=a, aggregate_sha256=canonical(a))
    else:
        result = read(PUBLIC)
    summary = verify(result)
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC, result)
    if PUBLIC.exists():
        require(read(PUBLIC) == result, "Identical published aggregate")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
