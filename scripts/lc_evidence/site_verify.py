"""Independent fixed-price producer support, technology transfer and calendar checks."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import project_case, site_cost
from . import site_verify_producer as pr
from . import site_verify_proof as proof
from .record import HERE, VERIFY, check_hashes, digest, fingerprints, finish
from .record import private_directory, read, require

REPORT = VERIFY / "lc_evidence_site_verify_20261219.json"
ORIGINAL = VERIFY / "lc_evidence_structure_20261219.json"
FILES = list(dict.fromkeys([
    Path(__file__).resolve(), HERE / "site_verify_producer.py", HERE / "site_verify_proof.py",
    pr.SPEC, *site_cost.FILES, ORIGINAL,
]))
RESOLUTION = pr.CHECK["positive_gain"]


def check_evidence(home):
    """Reopen the four filings and check display precision on the correct budget row."""
    import pdfplumber

    observations = read(project_case.audit("project_case"))["cip"]
    evidence = []
    for (name, page), entry in zip(project_case.CIP_PAGES.items(), observations):
        source = project_case.SOURCES[name]
        location = "实证准备_20261216/04_工程证据" if source["origin"] == "new" else "来源原件"
        path = home / location / (name + ".pdf")
        require(digest(path) == source["sha256"], "Original filing changed")
        fields = []
        with pdfplumber.open(path, pages=[page]) as pdf:
            tables = pdf.pages[0].extract_tables()
            require(project_case.cip_row(name, tables) == entry, "Wrong project or amount")
            for table in tables:
                for i, row in enumerate(table):
                    if len(row) == 13 and project_case.compact(row[1]).startswith(("496,610", "576,610")):
                        count = 3 if name == "YX_AR21" else 1
                        fields.append("".join(project_case.compact(r[8]) for r in table[i:i+count]))
        expected = "100%" if name == "YX_AR22" else f"{entry['engineering_progress_pct']:.2f}%"
        require(fields == [expected], "Engineering progress cell or precision")
        evidence.append(dict(label=name, description=source["title"], published=source["published"],
                             url=source["url"], pdf_page=page, printed=expected, sha256=source["sha256"]))
    require(len(evidence) == 4, "Source coverage")
    return evidence


def span(table, field):
    values = [float(r[field]) for r in table]
    return [min(values), max(values)]


def paired_rows(case, p, number, rule, alternative):
    cert = pr.recalculate(p, rule)
    c = cert.c
    meta = dict(id=number, **case, rule=rule, substituted=alternative, L=p.construction_lag,
                R=p.ramp_length, delta=p.depreciation)
    anchor = dict(**meta, J=c.investment, Q=c.q, P=c.spot, consumption=c.consumption[1],
                  usage=cert.utilization, shadow_min=cert.shadow_min, A=cert.constant,
                  wealth=cert.wealth(cert.state), debt_floor=p.debt_floors[1],
                  anchor_error=cert.anchor_error)
    ongoing = dict(**meta, **pr.permanent(cert))
    direction, stats = pr.pulses(cert, alternative)
    rows = []
    for label, use_rule, shift, prediction in [
        ("cross", alternative, direction, stats["benefit"]),
        ("cross_opposite", alternative, -direction, -3*stats["benefit"]),
        ("own", rule, direction, stats["own_loss"]),
    ]:
        path = pr.return_path(cert, use_rule, shift, prediction)
        if p.construction_lag >= 3:
            require(path["pv"] > RESOLUTION if label == "cross" else path["pv"] < -RESOLUTION,
                    "Paired deviation sign")
        else:
            require(abs(path["pv"]) <= RESOLUTION and not np.any(shift), "Matched limit")
        rows.append(dict(**meta, **stats, test=label, evaluated_as=use_rule,
                         predicted=prediction, periods=len(shift), **path))
    return anchor, ongoing, rows


def stats(ongoing, paths):
    return dict(anchors=len(ongoing),
                initial_consumption_increases=sum(r["first_consumption_change"] > 0 for r in ongoing),
                positive_prefix=sum(r["utility_prefix"] > RESOLUTION for r in ongoing),
                negative_upper=sum(r["all_continuations_upper"] < -RESOLUTION for r in ongoing),
                prefix=span(ongoing, "utility_prefix"),
                continuation_upper_on_whole_path=span(ongoing, "all_continuations_upper"),
                pv_by_rule={
                    rule: {
                        "own": span([r for r in paths if r["rule"] == rule and r["test"] == "own"], "pv"),
                        "cross": span([r for r in paths if r["rule"] == rule and r["test"] == "cross"], "pv"),
                        "start_fraction": span([r for r in paths if r["rule"] == rule], "pulse_over_J"),
                        "cross_positive": sum(r["test"] == "cross" and r["rule"] == rule and
                                              r["pv"] > RESOLUTION for r in paths),
                        "own_negative": sum(r["test"] == "own" and r["rule"] == rule and
                                            r["pv"] < -RESOLUTION for r in paths),
                    } for rule in pr.RULES})


def run(home=None):
    before = fingerprints(FILES)
    ref = read(ORIGINAL)
    require(ref["site"]["version"] == "5A-site-v1", "Reference changed")
    for path in site_cost.FILES:
        require(digest(path, lf=True) == ref["sha256_lf"][path.relative_to(site_cost.ROOT).as_posix()],
                "Check the original site and model sources")
    evidence = check_evidence(home) if home is not None else []
    bounds = proof.original_bounds()
    project, calendars = proof.project()
    anchors, ongoing, paths = [], [], []
    for i, (case, p) in enumerate(site_cost.scenarios()):
        for h, (rule, other) in enumerate([pr.RULES, pr.RULES[::-1]]):
            a, d, t = paired_rows(case, p, 2*i+h+1, rule, other)
            anchors.append(a)
            ongoing.append(d)
            paths.extend(t)

    def group(table, linear):
        return [r for r in table if r["sample"] == "timing" and (not linear or r["ramp"] == "linear")]

    audit = {
        "one_step": max(r["one_step_error"] for r in ongoing),
        "prefix": max(r["identity_error"] for r in ongoing),
        "anchor": max(r["anchor_error"] for r in anchors),
        "smallest_shadow": min(r["shadow_min"] for r in anchors),
        "consumption_lower_bound": min(r["c_floor"] for r in ongoing),
        "inherited_capacity_lower_bound": min(r["capacity_floor"] for r in ongoing),
        "permanent_E33": max(r["budget_error"] for r in ongoing),
        "return_errors": {k: max(r[k] for r in paths) for k in ("budget_error", "terminal_error", "gain_error")},
        "return_slacks": {k: min(r[k] for r in paths) for k in
                           ("min_c", "min_debt_slack", "min_J", "min_Q", "min_spare", "min_domain")},
    }
    examples = [r for r in paths if r["ramp"] == "linear" and r["exit"] == "synthetic" and
                r["line"] == "first" and r["L"] == 10 and r["R"] == 6 and r["test"] == "cross"]
    require(len(examples) == 2, "Frozen presentation case")
    cases = {x["id"] for x in examples}
    summary = dict(sha256_lf=before, plan=pr.PLAN, exact_polynomial=bounds,
                   anchors=len(anchors), finite_paths=len(paths), permanent_paths=len(ongoing),
                   primary=stats(group(ongoing, True), group(paths, True)),
                   all_ramps=stats(group(ongoing, False), group(paths, False)),
                   examples=[r for r in ongoing if r["id"] in cases] + examples,
                   audit=audit, project=project, filings_verified=evidence,
                   changed_model=False, market_cleared_after_deviation=False,
                   estimated_parameters=False, stochastic_optimality=False)
    require(before == fingerprints(FILES), "Concurrent source change")
    tables = {"anchors.csv": anchors, "nonreturn.csv": ongoing,
              "paired.csv": paths, "two_lines.csv": calendars}
    return json.loads(json.dumps(summary, default=lambda v: v.item(), allow_nan=False)), tables


def verify(data):
    check_hashes(data, FILES)
    require(data["plan"] == pr.PLAN and data["anchors"] == data["permanent_paths"] == 1090
            and data["finite_paths"] == 3270 and data["primary"]["anchors"] == 360,
            "Scenario support")
    for flag in ("changed_model", "market_cleared_after_deviation", "estimated_parameters",
                 "stochastic_optimality"):
        require(not data[flag], flag)
    require(data["exact_polynomial"] == proof.original_bounds(), "Exact spectral audit")
    project = data["project"]
    require(project["unique_line_calendars"] == 7560 and len(project["checks"]) == 16
            and all(r["compatible"][0] == 0 and r["best"]["error_pp"] > pr.PLAN["rounding_pp"][0]
                    for r in project["checks"]), "Project support")
    require(len(data["filings_verified"]) in (0, 4), "Partial filing audit")
    for r in data["filings_verified"]:
        require(project_case.SOURCES[r["label"]]["sha256"] == r["sha256"], "Evidence identity")
    audit = data["audit"]
    require(min(audit[k] for k in ["smallest_shadow", "consumption_lower_bound",
                                   "inherited_capacity_lower_bound"]) > 0 and
            min(audit["return_slacks"].values()) > 0 and audit["prefix"] < pr.CHECK["path"]
            and audit["return_errors"]["budget_error"] < pr.CHECK["budget"]
            and audit["return_errors"]["terminal_error"] < pr.CHECK["terminal"]
            and audit["return_errors"]["gain_error"] < pr.CHECK["path"]
            and audit["anchor"] < pr.CHECK["anchor"] and audit["one_step"] < pr.CHECK["one_period"]
            and audit["permanent_E33"] < pr.CHECK["budget"],
            "Positive domain")
    for scope, n in [("primary", 180), ("all_ramps", 540)]:
        part = data[scope]
        require(part["positive_prefix"] == part["negative_upper"] == part["anchors"] == 2*n,
                "Permanent challenge")
        for k in pr.RULES:
            z = part["pv_by_rule"][k]
            require(z["cross_positive"] == z["own_negative"] == n, "Technology comparison")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, help="New private output directory")
    cli.add_argument("--evidence", type=Path, help="Optional local root of the previously archived filings")
    args = cli.parse_args()
    if args.out is None:
        require(args.evidence is None, "Provide --out for a full calculation")
        publication = read(REPORT)
        verify(publication)
        require([r["label"] for r in publication["filings_verified"]] == list(project_case.CIP_PAGES),
                "Published source list")
        print("Verified published fingerprints, counts and short-lag polynomial bounds only.")
    else:
        output = private_directory(args.out)
        report, tables = run(args.evidence)
        verify(report)
        finish(output, report, tables)
        print("Verified anchors, return paths and filings:", report["anchors"],
              report["finite_paths"], len(report["filings_verified"]))
