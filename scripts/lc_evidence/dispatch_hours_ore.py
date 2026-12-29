"""#894. Same-block customs coverage, using signed historical surveys."""
from argparse import ArgumentParser
from datetime import date
from decimal import Decimal
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import re

from .record import ROOT, VERIFY, digest, fingerprints, mapped, months, read, require, rows, write_json


REG = ROOT / "references/lc_evidence_dispatch_hours_ore_20261230.json"
PUBLIC = VERIFY / REG.name
SOURCES = {
    "trade": ("emp_ore", "真实校准_20261225/入料A", ("核验", "复算"), "aligned.csv"),
    "lumps": ("sc_feed", "供给扩张_20261225/精矿A", ("核验", "核验B"), "blocks.csv"),
    "core": ("emp_inputs", "真实校准_20261225", ("投入A", "投入B"), "inputs.csv"),
    "hc": ("emp_late", "真实校准_20261225", ("工艺延后A", "工艺延后B"), "hc_secondary.csv"),
}
COLUMNS = {
    "th": ("th_sc", "th_mica"),
    "core": ("lc_output_spodumene_t", "lc_output_lepidolite_t"),
    "hc": ("sc_t", "mica_t"),
}
SCALES = ("0.85", "1.0", "1.1")
COMBINED = ("2025-01", "2025-02")
DOC = ROOT / "docs/894_lc_dispatch_hours_ore.md"
TEST = ROOT / "tests/test_lc_dispatch_hours_ore.py"


def certificate(key):
    return VERIFY / f"lc_evidence_{key}_20261225.json"


FILES = [REG, Path(__file__).resolve(), TEST, DOC,
         *(certificate(source[0]) for source in SOURCES.values())]


def canonical(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                             ensure_ascii=False, separators=(",", ":")).encode("utf8")).hexdigest()


def read_local(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def source_hashes():
    return {name: read(certificate(key))["local_sha256"][file]
            for name, (key, _, _, file) in SOURCES.items()}


def input_tables(study, edition, hashes):
    require(edition in ("A", "B"), "Two separately signed source editions")
    tables = {}
    for name, (_, directory, alternatives, file) in SOURCES.items():
        path = study / directory / alternatives["AB".index(edition)]
        require(read_local(path / "audit.json")["local_sha256"][file] == hashes[name],
                f"Local and portable receipts disagree for {file}")
        tables[name] = rows(path / file, hashes[name])
    return tables


def displayed(value, half=None):
    """Signed integer-tonne display floor for the original route columns."""
    center = Decimal(value).normalize()
    if half is None:
        step = min(0, center.as_tuple().exponent)
        half = Decimal(5).scaleb(step-1)
    else:
        half = Decimal(half)
    require(half >= 0 and center > half, "A nonnegative display margin on a positive flow")
    return (center-half, center, center+half)


def prior_release(published, target):
    if not published or not target:
        return None
    return date.fromisoformat(published[:10]) < date.fromisoformat(target[:10])


def frame(tables, first, last, variant):
    """Yield complete original time blocks without splitting the combined customs record."""
    calendar = months(first, last)
    require(bool(calendar) and (COMBINED[0] in calendar) == (COMBINED[1] in calendar),
            "The joint customs block is indivisible")
    trade = mapped(tables["trade"], "month")
    production = trade if variant == "th" else mapped(tables[variant], "month")
    for month in calendar:
        if month == COMBINED[1]:
            continue
        row = trade[month]
        span = COMBINED if month == COMBINED[0] else (month,)
        if len(span) == 2:
            combined = [r for r in tables["lumps"] if (r["first"], r["last"]) == COMBINED]
            require(len(combined) == 1 and all(not trade[m]["smm_lce_t"] for m in span),
                    "Exactly one joint observation and no standalone monthly customs estimates")
            b = displayed(combined[0]["lce_t"], combined[0]["lce_half_t"])
        else:
            b = displayed(row["smm_lce_t"], row["smm_lce_half_t"])
        sc, mica = (tuple(map(sum, zip(*(displayed(production[m][key]) for m in span))))
                    for key in COLUMNS[variant])
        yield dict(span=span, customs=b, sc=sc, ore=tuple(a+c for a,c in zip(sc,mica,strict=True)),
                   timing={k: prior_release(row["smm_issued"], row[v]) for k,v in
                           (("plan","plan_date"),("day10","day10"))})


def bound(customs, output, scale="1.0"):
    """Common share cap and strongest per-block minimum supply from other cohorts."""
    scale = Decimal(scale)
    require(scale > 0 and len(customs) == len(output) and len(output) > 0
            and all(b >= 0 and q > 0 for b,q in zip(customs,output,strict=True)),
            "Positive matching denominators and nonnegative resources")
    ratios = [(scale*b)/q for b,q in zip(customs,output,strict=True)]
    gaps = [max(Decimal(0), q-scale*b) for b,q in zip(customs,output,strict=True)]
    return dict(cap=min(Decimal(1), min(ratios)), below_one=sum(x < 1 for x in ratios),
                max_additional_t=max(gaps), ratios=ratios)


def cohort(blocks):
    counts = dict(months=sum(len(r["span"]) for r in blocks), blocks=len(blocks))
    timing = {k: dict(available=sum(r["timing"][k] is not None for r in blocks),
                      strict_prior=sum(r["timing"][k] is True for r in blocks))
              for k in ("plan","day10")}
    by_route = {}
    for key in ("sc","ore"):
        wide = {s:bound([r["customs"][2] for r in blocks], [r[key][0] for r in blocks], s) for s in SCALES}
        center = bound([r["customs"][1] for r in blocks], [r[key][1] for r in blocks])
        by_route[key] = dict(wide=wide, center=center)
    return dict(counts, timing=timing, routes=by_route)


def floor_hundred(value):
    return int(value // 100) * 100


def percent(value):
    return float(round(100*value, 2))


def aggregation(report):
    windows = {}
    for name, case in report.items():
        windows[name] = {k:case[k] for k in ("months","blocks")}
        windows[name]["routes"] = {
            key:dict(cap_percent=percent(route["wide"]["1.0"]["cap"]),
                     short_blocks=route["wide"]["1.0"]["below_one"])
            for key,route in case["routes"].items()
        }
    early = report["early"]["routes"]["ore"]
    late = report["holdout"]["routes"]["ore"]
    ceiling = early["wide"]["1.0"]["cap"]
    return dict(
        windows=windows,
        two_route_scale_cap_percent={name:{s:percent(case["wide"][s]["cap"]) for s in SCALES}
                                     for name,case in (("early",early),("holdout",late))},
        early_center_cap_percent=percent(early["center"]["cap"]),
        early_at_least_one_block_needs_lce_t_floor100={
            s:floor_hundred(early["wide"][s]["max_additional_t"]) for s in SCALES},
        holdout_rejects_early_ceiling_blocks={
            k:sum(x < ceiling for x in report[k]["routes"]["ore"]["wide"]["1.0"]["ratios"])
            for k in ("holdout","hc_holdout")},
        clocks={k:report[k]["timing"] for k in ("early","holdout")},
        eligible_feed_substitution_share_interval=[0,1],
    )


def audit_prior(report, old):
    """Match the already sealed private evaluation independently in exact decimal arithmetic."""
    for name, g in report.items():
        baseline = old["reports"][name]
        require(all(g[k] == baseline[k] for k in ("months","blocks")) and
                g["timing"] == baseline["clocks"], "Signed window and release census")
        for key, route in g["routes"].items():
            outcomes = [(route["center"],baseline["center"][key])]
            outcomes += [(r,baseline["results"][key][s]) for s,r in route["wide"].items()]
            for actual, expected in outcomes:
                require(actual["below_one"] == expected["below_one"]
                        and isclose(float(actual["cap"]), expected["cap"], rel_tol=0, abs_tol=1.e-12)
                        and isclose(float(actual["max_additional_t"]), expected["max_additional_t"],
                                    rel_tol=0, abs_tol=1.e-8),
                        "Double replay reproduces the registered cohort bounds")


def registration():
    plan = read(REG)
    require(plan["id"] == 894 and tuple(plan["combined_block"]) == COMBINED and
            tuple(plan["trade_scales"]) == SCALES and
            plan["windows"]["early"] == ["2024-08","2025-03","th"],
            "Registered early-window design")
    return plan


def replay(lab):
    plan = registration()
    before = fingerprints(FILES)
    lab = lab.resolve()
    private = (lab / "结构续验_20261230" / "矿源").resolve()
    require(not private.is_relative_to(ROOT), "Use the private archive outside the repository")
    study = lab.parent.parent
    seals = plan["prior"]
    require(digest(private / "登记.md") == seals["registration"] and
            digest(private / "签收.json") == seals["receipt"], "Private plan and audit receipt")
    old_hashes = read_local(private / "签收.json")["hashes"]
    require(old_hashes["登记.md"] == seals["registration"] and
            all(old_hashes[f"复算{e}.json"] == seals["replay"] for e in "AB"),
            "Private receipt attests both editions")
    reports = []
    sources = source_hashes()
    for edition in "AB":
        old_file = private / f"复算{edition}.json"
        require(digest(old_file) == seals["replay"], "Private replay fingerprint")
        prior = read_local(old_file)
        require(all(prior["signature"]["input"][key]["sha256"] == sha
                    for key,sha in sources.items()), "Private and portable input lineage matches")
        tables = input_tables(study,edition,sources)
        report = {key:cohort(list(frame(tables,*case))) for key,case in plan["windows"].items()}
        audit_prior(report,prior)
        reports.append(report)
    require(reports[0] == reports[1] and fingerprints(FILES) == before,
            "Exact A and B replay with stable source fingerprints")
    aggregate = aggregation(reports[0])
    result = dict(id=894, sha256_lf=before, prior=seals, inputs=sources, editions=2,
                  aggregate=aggregate, aggregate_sha256=canonical(aggregate))
    verify(result)
    return result


def verify(result):
    plan = registration()
    require(set(result) == {"id","sha256_lf","prior","inputs","editions","aggregate","aggregate_sha256"}
            and result["id"] == 894 and result["sha256_lf"] == fingerprints(FILES)
            and result["prior"] == plan["prior"] and result["inputs"] == source_hashes()
            and result["editions"] == 2
            and all(re.fullmatch(r"[0-9a-f]{64}", v) for group in ("prior","inputs") for v in result[group].values()),
            "Portable signatures and two input editions")
    a = result["aggregate"]
    require(result["aggregate_sha256"] == canonical(a) and set(a) == {
        "windows","two_route_scale_cap_percent","early_center_cap_percent",
        "early_at_least_one_block_needs_lce_t_floor100","holdout_rejects_early_ceiling_blocks",
        "clocks","eligible_feed_substitution_share_interval"
    } and set(a["windows"]) == set(plan["windows"]), "Aggregate-only signed schema")
    for name, window in a["windows"].items():
        first,last,_ = plan["windows"][name]
        calendar = months(first,last)
        n = len(calendar)-int(all(m in calendar for m in COMBINED))
        require(set(window) == {"months","blocks","routes"} and window["months"] == len(calendar)
                and window["blocks"] == n and set(window["routes"]) == {"ore","sc"},
                "Exact signed coverage without a split combined block")
        for route in window["routes"].values():
            require(set(route) == {"cap_percent","short_blocks"} and
                    0 <= route["cap_percent"] <= 100 and
                    type(route["short_blocks"]) is int and 0 <= route["short_blocks"] <= n,
                    "Valid bounded summary without observations")
        require(window["routes"]["ore"]["cap_percent"] <= window["routes"]["sc"]["cap_percent"]
                and window["routes"]["ore"]["short_blocks"] >= window["routes"]["sc"]["short_blocks"],
                "Both routes have a weakly tighter resource bound")
    require(set(a["two_route_scale_cap_percent"]) == {"early","holdout"},
            "Frozen early and late scale experiments")
    for key, v in a["two_route_scale_cap_percent"].items():
        require(set(v) == set(SCALES) and 0 <= v["0.85"] <= v["1.0"] <= v["1.1"] <= 100 and
                v["1.0"] == a["windows"][key]["routes"]["ore"]["cap_percent"], "Scale ordering")
    floor = a["early_at_least_one_block_needs_lce_t_floor100"]
    require(set(floor) == set(SCALES) and all(type(v) is int and v % 100 == 0 for v in floor.values())
            and floor["0.85"] >= floor["1.0"] >= floor["1.1"] >= 0 and
            0 <= a["early_center_cap_percent"] <= a["two_route_scale_cap_percent"]["early"]["1.0"],
            "Conservative early tonnes and display sensitivity")
    held = a["holdout_rejects_early_ceiling_blocks"]
    require(set(held) == {"holdout","hc_holdout"} and all(type(v) is int and
            0 <= v <= a["windows"][k]["blocks"] for k,v in held.items()), "Late rejection counts")
    require(set(a["clocks"]) == {"early","holdout"}, "Registered timing windows")
    for name, timing in a["clocks"].items():
        require(set(timing) == {"plan","day10"}, "Two timing checks")
        for item in timing.values():
            require(set(item) == {"available","strict_prior"} and all(type(v) is int for v in item.values())
                    and 0 <= item["strict_prior"] <= item["available"] <= a["windows"][name]["blocks"],
                    "Only dated prior information can count")
    require(a["eligible_feed_substitution_share_interval"] == [0,1], "No substitution fraction identified")
    return dict(id=894, signed_windows=len(a["windows"]), editions=2,
                early_cap_percent=a["two_route_scale_cap_percent"]["early"]["1.0"])


def main():
    parser = ArgumentParser()
    parser.add_argument("--lab", type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    require(args.lab is not None or not args.publish, "Publication requires double replay")
    result = replay(args.lab) if args.lab else read(PUBLIC)
    summary = verify(result)
    if args.publish:
        if PUBLIC.exists():
            require(read(PUBLIC) == result, "Do not overwrite an existing release")
        else:
            write_json(PUBLIC,result)
    print(json.dumps(summary,ensure_ascii=False))


if __name__ == "__main__":
    main()
