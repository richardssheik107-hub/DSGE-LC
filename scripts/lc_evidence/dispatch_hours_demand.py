"""#901. Cathode output and separately printed national carbonate use."""
from argparse import ArgumentParser
from calendar import monthrange
from datetime import date, timedelta
from hashlib import sha256
from itertools import product
import json
from math import floor, isclose, isfinite
from pathlib import Path
import re

from . import dispatch_downstream_evidence as prior, usage
from .record import ROOT, VERIFY, digest, doc, fingerprints, mapped, months, read, require, rows, write_json


REG = ROOT / "references/lc_evidence_dispatch_hours_demand_20261230.json"
PUBLIC = VERIFY / REG.name
TRANSFER = ROOT / "references/lc_evidence_dispatch_transfer_20261229.json"
ROUTE = ROOT / "references/lc_evidence_dispatch_industry_route_demand_20261229.json"
WORKBOOK = ROOT / "references/core_panel_verification_20261210.json"
FILES = [REG, Path(__file__).resolve(), ROOT / "docs/901_lc_dispatch_hours_demand.md",
         ROOT / "tests/test_lc_dispatch_hours_demand.py", prior.REG, TRANSFER, ROUTE,
         Path(prior.__file__), Path(usage.__file__), usage.CATALOG, doc("intake"), WORKBOOK]
LABELS = dict(LFP="磷酸铁锂产量", N="三元材料产量", n3="3系NCM", n5="5系NCM",
              n6="6系NCM", n8="8系NCM", nca="NCA", LCO="钴酸锂产量", LMO="锰酸锂产量",
              B="锂电碳酸锂总耗用量", D="碳酸锂总需求量", T="传统工碳需求")
L = {"LFP": ("LFP",)}
LN = dict(L, ordinary=("n3", "n5"))
LN6 = dict(L, ordinary=("n3", "n5", "n6"))
EXTRA = dict(LCO=("LCO",), LMO=("LMO",))
PRODUCTS = dict(L=L, LN=LN, LN6=LN6, five={**LN, **EXTRA}, six={**LN6, **EXTRA},
                wide=dict(L, allN=("N",)))
PERIODS = {"early": ["2024-08", "2025-03"], "late": ["2025-05", "2026-06"]}
UNITS = ("t", "t/d")
SCREEN = ("strict", "all")


def canonical(x):
    return sha256(json.dumps(x, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def plan():
    r = read(REG)
    require(r["id"] == 901 and r["windows"] == PERIODS and r["radius_t"] == [.5, 2]
            and all(re.fullmatch("[0-9a-f]{64}", h) for h in r["prior"].values()),
            "Original windows, display radii and signed private registration")
    return r


def intervals():
    rates = usage.ranges(usage.firm_rows()[0])
    return dict(rates, allN=[0., rates["ordinary"][1]])


def earlier(issue, quote):
    return date.fromisoformat(issue[:10]) < date.fromisoformat(quote) if quote else None


def duration(m):
    return monthrange(*map(int, m.split("-")))[1]


def direction(box):
    return 1 if box[0] > 1.e-8 else -1 if box[1] < -1.e-8 else 0


def choose(tables, priority, dates):
    """A different edition can never supply the middle of a change or a turn."""
    require(dates and months(dates[0], dates[-1]) == list(dates), "Natural adjacency")
    return next((k for k in priority if all(m in tables[k] for m in dates)), None)


def bounds(terms, method):
    """Each element is a signed material difference, its half-width, and ONE shared rate."""
    require(terms and method in ("A", "B"), "Two interval methods")
    for x, r, (a, b) in terms:
        require(all(map(isfinite, (x, r, a, b))) and r >= 0 and 0 <= a <= b, "Valid input box")
    if method == "A":
        return (sum((x-r)*(a if x >= r else b) for x, r, (a, b) in terms),
                sum((x+r)*(b if x >= -r else a) for x, r, (a, b) in terms))
    vertices = list(product(*(t[2] for t in terms)))
    return (min(sum((t[0]-t[1])*j for t, j in zip(terms, v)) for v in vertices),
            max(sum((t[0]+t[1])*j for t, j in zip(terms, v)) for v in vertices))


def comparison(table, dates, product_id, radius, units, rates, method):
    require(1 <= len(dates) <= 2 and units in UNITS and radius >= 0, "Level or one change")
    require(months(dates[0], dates[-1]) == list(dates), "Adjacent dates")
    columns = PRODUCTS[product_id]
    weights = [(1 if m == dates[-1] else -1)/(duration(m) if units == "t/d" else 1)
               for m in dates]
    width = radius*sum(map(abs, weights))

    def amount(keys):
        return sum(w*sum(table[m][k] for k in keys) for w,m in zip(weights, dates))

    proxy = bounds([(amount(keys), len(keys)*width, rates[name])
                    for name,keys in columns.items()], method)
    value = amount(("use",))
    use = (value-width, value+width)
    rest = (use[0]-proxy[1], use[1]-proxy[0])
    return dict(use=use, proxy=proxy, rest=rest, gap=max(0., rest[0], -rest[1]),
                u=direction(use), p=direction(proxy))


def turn(signs, estimate):
    if 0 in signs or 0 in estimate:
        return "mixed"
    if signs[0] != signs[1]:
        return "same_turn" if signs == estimate else "miss_turn"
    if estimate[0] != estimate[1]:
        return "false_turn"
    return "same_nonturn" if signs == estimate else "opposite_nonturn"


def sealed(lab, spec):
    """Check the complete receipt before interpreting any signed paths. Never run private code."""
    lab = lab.resolve()
    require(not lab.is_relative_to(ROOT) and lab.is_dir(), "External archive required")
    matches = [p for p in lab.glob("*/*/SHA256SUMS") if p.resolve().is_relative_to(lab)
               and digest(p) == spec["prior"]["receipt"]]
    require(len(matches) == 1, "Unique private receipt")
    seal = matches[0]
    directory = seal.parent
    signed = {}
    for line in seal.read_text(encoding="utf8").splitlines():
        h, name = line.split("  ", 1)
        path = directory/name
        require(path.resolve().parent == directory and digest(path) == h, "Sealed artifact")
        signed[name] = path
    require(len(signed) == 12 and digest(signed["sources.csv"]) == spec["prior"]["sources"]
            and digest(signed["audit.json"]) == spec["prior"]["replay"], "Survey and replay hashes")
    study = lab.parent.parent
    roots = dict(repo=ROOT, study=study, dst=directory, desktop=study.parent.parent)
    manifest = mapped(rows(signed["sources.csv"]), "key")
    files = {}
    for key, row in manifest.items():
        base, tail = row["path"].split("/", 1)
        p = (roots[base] / tail).resolve()
        require(p.is_relative_to(roots[base]) and digest(p) == row["sha256"], "Source signature")
        files[key] = p
    require(len(files) == 72 and digest(files["pre"]) == spec["prior"]["registration"],
            "All original inputs and private registration")
    return signed, files


def clocks(files, edition):
    use = mapped(rows(files["data"], read(prior.REG)["files"]["05_use/data.csv"]), "date")
    strict = mapped(rows(files["strict"], read(prior.REG)["files"]["05_use/strict.csv"]), "date")
    public = mapped(rows(files["public_bodies"], read(prior.REG)["files"]["05_use/public_bodies.csv"]), "date")
    all_use = {**mapped(rows(files["prior"]), "date"), **use}
    require(sorted(all_use) == months("2024-01","2026-09") and len(strict) == 16
            and strict == {k:v for k,v in use.items() if v["quality"] == "strict"}, "Release roster")
    for m, row in all_use.items():
        source = public[m]
        end = date.fromisoformat(m+"-01")+timedelta(days=duration(m))
        dated = row["published"][:10] == row["url_day"] and date.fromisoformat(row["url_day"]) >= end
        require(source["url"] == row["url"] and source["published"] == row["published"]
                and int(source["value"] or source["summary_value"]) == int(row["value"])
                and row["unit"] == "吨" and dated == (row["quality"] == "strict"),
                "Survey evidence, unit and month-end filter")
    cal = mapped(rows(files[edition+"core.csv"]), "month")
    targets = [r for r in rows(files[edition+"targets.csv"]) if r["group"] == "frozen"]
    active = [m for pair in PERIODS.values() for m in months(*pair)]
    require([r["month"] for r in targets] == active and
            all(cal[r["month"]]["day"] == r["price_day"] for r in targets), "Original D10 calendar")
    stats = {}
    for tag, span in PERIODS.items():
        group = months(*span)
        good = [m for m in group if m in strict]
        after = {m:(date.fromisoformat(m+"-01")+timedelta(days=duration(m))).isoformat()[:7] for m in group}
        known = [m for m in good if after[m] in cal]
        stats[tag] = dict(months=len(group), strict=len(good),
                          url_mismatch=sum(use[m]["quality"]=="date_mismatch" for m in group),
                          premature=sum(use[m]["quality"]=="pre_month_end" for m in group),
                          before=sum(earlier(use[m]["published"],cal[m]["day"]) for m in good),
                          next_observed=len(known),
                          before_next=sum(earlier(use[m]["published"],cal[after[m]]["day"]) for m in known))
    return cal, use, strict, stats

def materials(files, signed, spec, cal, use):
    from pypdf import PdfReader
    import openpyxl

    tables = {}
    for code, (cover, start, stop, predictions) in spec["reports"].items():
        times = months(start, stop)
        with files[code].open("rb") as f:
            pdf = PdfReader(f)
            require(cover.replace("-", "/") in pdf.pages[0].extract_text(), "Edition cover")
            text = pdf.pages[4].extract_text()
        require(len(re.findall(r"月\s*E", text)) == predictions, "Exclude forecasts")
        lines = {k:prior.table_row(text, name, len(times)+predictions) for k,name in LABELS.items()}
        tab = {}
        for i,m in enumerate(times):
            row = {k:r[i] for k,r in lines.items()}
            require(sum(row[k] for k in ("n3","n5","n6","n8","nca")) == row["N"]
                    and abs(row["D"]-row["B"]-row["T"]) <= 2, "No duplicate ternary or use rows")
            tab[m] = dict(row, edition=cover)
        tables[code] = tab
    require(digest(files["smmb"]) == read(WORKBOOK)["sources"]["smm"]["sha256"], "Workbook")
    original = rows(files["smm"], read(doc("intake"))["files"]["cathodes.csv"]["sha256"])
    book = openpyxl.load_workbook(files["smmb"], read_only=True, data_only=True)
    try:
        sheet = book["SMM月度新能源金属材料产量"]
        data = list(sheet.iter_rows(min_col=13, max_col=20, max_row=max(
            int(x["source_row"]) for x in original if x["date"][:7] >= PERIODS["early"][0]), values_only=True))
        require(all(v == "实物吨" for v in data[2]), "Product tonnes")
        smm = {}
        for x in original:
            if x["date"][:7] < PERIODS["early"][0]:
                continue
            vals = data[int(x["source_row"])-1]
            labels = ("lfp","lco","ncm333","ncm523","ncm622","ncm811","lmo","ncm_reported")
            require(all(a == float(x[b+"_t"]) for a,b in zip(vals,labels,strict=True)), "SMM versus #31c")
            keys = ("LFP","LCO","n3","n5","n6","n8","LMO","N")
            smm[x["date"][:7]] = dict(zip(keys,vals,strict=True),edition="2025-10-16")
    finally:
        book.close()
    tables["SMM"] = smm
    bridge = rows(files["831_input"], read(ROUTE)["sha256"])
    tables["CITIC"] = {}
    for r in bridge:
        require(r["cathode_source_page"] == "15" and r["cathode_source_id"] == "citic_smm_may_bridge"
                and float(r["cathode_lfp_half_t"]) == float(r["cathode_ncm_total_half_t"]) == .5,
                "Unchanged paired production scope and display widths from #831")
        tables["CITIC"][r["month"]] = dict(LFP=float(r["cathode_lfp_t"]),
            N=float(r["cathode_ncm_total_t"]),edition=r["cathode_report_date"])
    active = {m for span in PERIODS.values() for m in months(*span)}
    check = rows(signed["source_columns.csv"])
    require({(r["code"],r["month"]) for r in check} ==
            {(k,m) for k,t in tables.items() for m in t if m in active}, "Whole material roster")
    for r in check:
        m = r["month"]
        v = tables[r["code"]][m]
        require(all(v[k] == float(r[k]) for k in LABELS if k in v) and v["edition"] == r["edition"]
                and r["D10"] == cal[m]["day"] and int(use[m]["value"]) == int(r["use"]),
                "Re-extracted material observations match the private receipt")
        v["use"] = int(r["use"])
    return tables, dict(edition_months=len(check),
        before=sum(earlier(r["edition"],r["D10"]) for r in check),
        distinct_total=sum(bool(r["D"]) and abs(float(r["D"])-int(r["use"]))>1 for r in check),
        reported_total=sum(bool(r["D"]) for r in check))


def evaluate(signed, tables, strict, method):
    rates = intervals()
    old = read(signed["audit.json"])
    require(old["coefficients"] == rates and old["actual_use_formula"] is None, "Input scope")
    checks = rows(signed["tests.csv"])
    turns = rows(signed["turns.csv"])
    require(len(checks) == old["detail_count"] and len(turns) == old["turn_count"], "Full checks")

    def compare(row, dates):
        tag, panel = row["period"], row["panel"]
        require(all(m in months(*PERIODS[tag]) and (row["quality"]=="all" or m in strict)
                    for m in dates), "Within-period dates and strict endpoints")
        priority = ["20250920","20250426"] if tag=="early" else ["F302"]
        code = choose(tables, priority if panel == "primary" else [panel], dates)
        require(code is not None and code == row["code"], "Whole tuple in a single edition")
        def leg(ms):
            return comparison(tables[code], ms, row["basket"], float(row["halfwidth"]),
                              row["units"], rates, method)
        return leg

    accum = {}
    def counts(row):
        key = tuple(row[k] for k in ("panel","period","units","quality","basket","halfwidth"))
        return accum.setdefault(key, dict(levels=0,negative=0,changes=0,same=0,opposite=0,triples=0,
            U_turns=0,same_turn=0,miss_turn=0,false_turn=0,turn_uncertain=0,constant_rest_possible_each=0,
            min_abs_rest_sum=0., abs_U_change_sum=0.))

    paired = {}
    for row in checks:
        dates = months(row["start"], row["end"])
        v = compare(row, dates)(dates)
        actual = [*v["use"], *v["proxy"], *v["rest"], v["gap"], v["u"], v["p"]]
        keys = ("use_lo","use_hi","proxy_lo","proxy_hi","rest_lo","rest_hi","required_abs","du_sign","dp_sign")
        require(all(isclose(a,float(row[b]),abs_tol=1.e-7,rel_tol=1.e-12)
                    for a,b in zip(actual,keys,strict=True)), "Signed interval replay")
        acc = counts(row)
        if len(dates) == 1:
            acc["levels"] += 1
            acc["negative"] += v["rest"][1] < 0
        else:
            acc["changes"] += 1
            acc["same"] += v["p"]*v["u"] == 1
            acc["opposite"] += v["p"]*v["u"] == -1
            acc["constant_rest_possible_each"] += v["gap"] == 0
            acc["min_abs_rest_sum"] += v["gap"]
            acc["abs_U_change_sum"] += abs(sum(v["use"])/2)
        if row["kind"] == "change" and row["quality"] == "strict" and row["period"] == "late":
            key = row["panel"], row["units"], row["basket"], float(row["halfwidth"])
            paired.setdefault(key, {})[tuple(dates)] = (v["u"],v["p"])
    for row in turns:
        dates = [row["start"],row["middle"],row["end"]]
        calc = compare(row, dates)
        a,b = calc(dates[:2]), calc(dates[1:])
        signs = (a["u"], b["u"])
        proxy = (a["p"], b["p"])
        require(turn(signs,proxy) == row["result"] and
                signs+proxy == tuple(int(row[k]) for k in ("U1","U2","P1","P2")), "Turning points")
        acc = counts(row)
        acc["triples"] += 1
        acc["U_turns"] += signs[0]*signs[1] < 0
        if row["result"] in ("same_turn","miss_turn","false_turn"):
            acc[row["result"]] += 1
        acc["turn_uncertain"] += row["result"] == "mixed"
    for row in rows(signed["summary.csv"]):
        require(all(isclose(v,float(row[k]),abs_tol=1.e-7,rel_tol=1.e-12)
                    for k,v in counts(row).items()), "Reconstructed private summary")
    return paired


def common(left, right):
    keys = left.keys() & right.keys()
    require(len(keys)>=2 and all(left[k][0]==right[k][0] for k in keys), "Same national benchmark")
    return dict(pairs=len(keys), conflict=sum(left[k][1]*right[k][1] == -1 for k in keys),
                first_matches=sum(left[k][0]*left[k][1] == 1 for k in keys),
                second_matches=sum(right[k][0]*right[k][1] == 1 for k in keys))


def aggregate(signed, paired):
    base, wide = {}, {}
    for r in rows(signed["summary.csv"]):
        key = r["panel"], r["period"], r["units"], r["quality"], r["basket"]
        (base if float(r["halfwidth"])==.5 else wide)[key] = r
    require(base.keys() == wide.keys() and len(base)==320, "All precision checks")
    tests = ("negative","same","opposite","fixed_sign","same_turn","miss_turn","false_turn","turn_uncertain")
    require(all(base[k][t]==wide[k][t] for k in base for t in tests), "Fourfold display check")
    data = {}
    for period, unit, screen in product(PERIODS, UNITS, SCREEN):
        r = base["primary",period,unit,screen,"LN"]
        n, changes, triples = [int(r[k]) for k in ("levels","changes","triples")]
        data["/".join((period,unit,screen))] = dict(
            levels=n, changes=changes, triples=triples,
            matches=int(r["same"]) if changes>=2 else None,
            turns=int(r["U_turns"]) if triples>=2 else None,
            matched_turns=int(r["same_turn"]) if triples>=2 else None)
    contrasts, magnitude = {}, {}
    for unit in UNITS:
        first,second = (paired[p,unit,"wide",.5] for p in ("primary","CITIC"))
        contrasts[unit] = common(first,second)
        r = base["primary","late",unit,"strict","LN"]
        magnitude[unit] = dict(
            min_total_change_gap_bp=floor(10000*float(r["min_abs_rest_sum"])/float(r["abs_U_change_sum"])),
            zero_in_gap=int(r["constant_rest_possible_each"]))
    alt = {k:int(base["primary","late","t/d","strict",k]["same"]) for k in PRODUCTS}
    return dict(primary=data, common=contrasts, magnitude=magnitude, daily_sensitivity=alt,
                negative_six=int(base["primary","late","t","strict","six"]["negative"]),
                smm_early_all_daily=int(base["SMM","early","t/d","all","LN"]["same"]))


def replay(lab):
    spec = plan()
    signed, files = sealed(lab, spec)
    result = []
    for edition in "AB":
        cal, use, strict, timing = clocks(files, edition)
        tables, releases = materials(files, signed, spec, cal, use)
        pairs = evaluate(signed, tables, strict, edition)
        result.append(dict(timing=timing, materials=releases, **aggregate(signed,pairs)))
    require(result[0]==result[1], "Two dated calendars, two independent interval methods")
    return dict(id=901, sha256_lf=fingerprints(FILES), prior=spec["prior"], editions=2,
                aggregate=result[0], aggregate_sha256=canonical(result[0]))

def verify(result):
    spec = plan()
    require(set(result)=={"id","prior","editions","sha256_lf","aggregate","aggregate_sha256"}
            and result["id"]==901 and result["editions"]==2 and result["prior"]==spec["prior"]
            and result["sha256_lf"]==fingerprints(FILES), "Signed portable inputs, method and replay")
    a = result["aggregate"]
    require(set(a)=={"timing","materials","primary","common","magnitude","daily_sensitivity",
                     "negative_six","smm_early_all_daily"} and canonical(a)==result["aggregate_sha256"],
            "Aggregate-only schema and fingerprint")
    def bounded(row, names, n):
        return set(row)==set(names.split()) and all(type(v) is int and 0<=v<=n for v in row.values())
    require(set(a["timing"])==set(PERIODS)
            and set(a["primary"])=={"/".join(ids) for ids in product(PERIODS,UNITS,SCREEN)}
            and set(a["common"])==set(a["magnitude"])==set(UNITS), "All windows")
    for name, period in PERIODS.items():
        n = len(months(*period))
        t = a["timing"][name]
        require(bounded(t, "months strict url_mismatch premature before next_observed before_next", n)
                and t["months"]==n==t["strict"]+t["url_mismatch"]+t["premature"]
                and t["before"]==0 and t["before_next"]<=t["next_observed"]<=t["strict"],
                "No ex-post use observable at its D10")
        for screen in SCREEN:
            pair = [a["primary"]["/".join((name,unit,screen))] for unit in UNITS]
            for r in pair:
                require(set(r)=={"levels","changes","triples","matches","turns","matched_turns"}
                        and 0<=r["triples"]<r["changes"]<r["levels"]<=n
                        and (screen!="strict" or r["levels"]==t["strict"])
                        and (r["matches"] is None if r["changes"]<2 else
                             type(r["matches"]) is int and 0<=r["matches"]<=r["changes"])
                        and ((r["turns"] is r["matched_turns"] is None) if r["triples"]<2 else
                             0<=r["matched_turns"]<=r["turns"]<=r["triples"]), "Coverage and suppression")
            require(all(pair[0][k]==pair[1][k] for k in ("levels","changes","triples")),
                    "Same coverage in both units")
    m = a["materials"]
    require(bounded(m,"edition_months before distinct_total reported_total",100)
            and m["before"]==0 and m["distinct_total"]==m["reported_total"]<=m["edition_months"],
            "Later historical editions, distinct demand series")
    for unit in UNITS:
        x,y = a["common"][unit],a["magnitude"][unit]
        require(bounded(x,"pairs conflict first_matches second_matches",6) and x["pairs"]>=2
                and max(x.values())==x["pairs"] and bounded(y,"min_total_change_gap_bp zero_in_gap",10000)
                and y["zero_in_gap"]==0, "Common strict pairs and nonzero gaps")
    d = a["primary"]["late/t/d/strict"]
    require(bounded(a["daily_sensitivity"]," ".join(PRODUCTS),d["changes"])
            and a["daily_sensitivity"]["LN"]==d["matches"]==d["changes"]
            and 0<=a["negative_six"]<=d["levels"] and 0<=a["smm_early_all_daily"]<=7
            and a["common"]["t/d"]["conflict"]>0, "Direction is source dependent")
    return dict(id=901, strict=sum(t["strict"] for t in a["timing"].values()),
                daily_matches=d["matches"], common_conflicts=a["common"]["t/d"]["conflict"])


def main():
    parser = ArgumentParser()
    parser.add_argument("--lab", type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    require(args.lab or not args.publish, "Dual replay required to publish")
    result = replay(args.lab) if args.lab else read(PUBLIC)
    summary = verify(result)
    if args.lab and PUBLIC.exists():
        require(result==read(PUBLIC), "Private replay must equal the release")
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
