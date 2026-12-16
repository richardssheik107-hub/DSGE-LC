"""Build an offline review of public counts and synthetic diagnostics. No local workbook is read."""

import argparse
import csv
import hashlib
import json
import re
from itertools import pairwise
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGE = ROOT / "docs/validation"
TEMPLATE = HERE / "review_template.html"
KEYS = ["measurement", "calendar", "lots", "integrated", "link", "expansion", "settled", "tree"]
TABLES = ["integrated_scores", "link_scores", "tree_responses"]


def validate(x):
    if not x:
        raise ValueError("review data failed consistency checks")


def sha(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def filename(k):
    return STAGE / ("lc_phase1_" + k + "_20261216." + ("csv" if k in TABLES else "json"))


def source_hashes():
    items = [filename(k) for k in KEYS + TABLES] + [
        TEMPLATE,
        Path(__file__),
        HERE / "release_clock.py",
        HERE / "check_preview.py",
        ROOT / "references/lc_phase1_calendar_20261216.json",
        ROOT / "references/lc_phase1_lots_20261216.json",
        ROOT / "references/lc_phase1_sources_20261216.csv",
    ]
    return {x.relative_to(ROOT).as_posix(): sha(x) for x in items}


def get(k):
    return json.loads(filename(k).read_text(encoding="utf8"))


def rows(file):
    with file.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def visibility(summary, links, origins):
    from datetime import timedelta

    from release_clock import calendar, coverage, load, month_end

    source = load()
    monthly = {}
    for hold in (0, 7):
        tab = calendar(source, hold)
        validate(all(summary[f"{hold}_{r['field']}"] == r for r in coverage(tab, hold)))
        gaps = {
            m["month"]: [m["month"] + "上中下"[i] + "旬" for i, t in enumerate(m["dekads"]) if t is None]
            for m in source["months"]
        }
        values = []
        for previous, r in pairwise(tab):
            entry = {k: r[k].isoformat() if r[k] else None for k in ("P", "M", "Q_late", "QU", "PQUM")}
            entry.update(
                month=r["month"], source=r["QU_source"], gaps=gaps[previous["month"]] + gaps[r["month"]]
            )
            if r["QU_source"]:
                k = r["QU_source"]
                links[k] = origins.get(k) or source["additional_sources"][k]["url"]
            entry["cutoffs"] = {
                "by_day_" + str(d): (r["end"] + timedelta(days=d)).isoformat() for d in (0, 5, 10, 15, 93)
            }
            entry["cutoffs"]["at_next_month_end"] = month_end(
                (r["end"] + timedelta(days=1)).isoformat()[:7]
            ).isoformat()
            entry["cutoffs"]["eventually"] = None
            values.append(entry)
        monthly[str(hold)] = values
    return monthly


def assemble():
    q = get("measurement")
    times = get("calendar")["calendar"]
    lot = get("lots")
    company = json.loads((ROOT / "references/lc_phase1_lots_20261216.json").read_text(encoding="utf8"))
    origins = {r["key"]: r["url"] for r in rows(ROOT / "references/lc_phase1_sources_20261216.csv")}
    docs = {k: v["url"] for k, v in company["files"].items()}
    links = {k: origins[k] for k in ("TQ_EIA", "ORELINK", "SMM_LINK")}
    links.update({k: docs[k] for k in ("SSE23_ISSUER", "SSE23_JUNE", "CNINFO20", "CNINFO21")})
    validate(q["model"]["empirical"] == 0 and not q["fitted_to_market_data"])
    coverage = {str(r["report_hold_days"]) + "_" + r["field"]: r for r in times["coverage"]}
    validate(coverage["0_PQUM"]["eventually"] == q["counts"]["joint_changes"])
    months = visibility(coverage, links, origins)
    validate(all(re.fullmatch(r'https://[^\s<>"\x27]+', url) for url in links.values()))
    scores = {}
    for r in rows(filename("integrated_scores")):
        if (
            r["hold"] == "0"
            and r["cutoff"] != "next_end"
            and r["plan"] in ("PQ", "PQM", "PQ_round", "PQM_round")
        ):
            scores["|".join(r[k] for k in ("target", "cutoff", "plan"))] = float(r["integrated_score"])
    linkscores = {}
    for r in rows(filename("link_scores")):
        if float(r["sd"]) == 0.001 and r["price"] == "same_quote":
            validate(r["plan"] == ("PQM_round_R" if r["cutoff"] in ("5", "10") else "PQM_round"))
            key = "|".join(
                [*(r[k] for k in ("target", "cutoff", "form", "lag")), str(round(float(r["gamma"]) * 4))]
            )
            linkscores[key] = [float(r[k]) for k in ("without_M", "informed", "fixed")]
    validate(len(scores) == 64 and len(linkscores) == 320)
    for key, (base, informed, fixed) in linkscores.items():
        target, cutoff, _, lag, step = key.split("|")
        validate(abs(base - scores[f"{target}|{cutoff}|PQ_round"]) < 1e-11)
        if step == "0":
            validate(abs(informed - fixed) < 1e-11)
            if lag == "0" and cutoff in ("0", "15"):
                validate(abs(informed - scores[f"{target}|{cutoff}|PQM_round"]) < 1e-11)
    for k in ("link", "integrated"):
        data = get(k)
        for rel, h in data["sha256_lf"].items():
            validate(sha(ROOT / rel) == h)
    old = get("expansion")["checks"]
    audit = get("settled")["validation"]
    tree = get("tree")["tree"]
    validate(audit["sampled_gate"] and tree["complete"] and audit["policy_sha256"] == tree["policy_sha256"])
    validate(sha(filename("tree_responses")) == tree["outputs"]["responses.csv"])
    reports = []
    for scale in ("0.001", "0.01"):
        r = old[scale]
        reports.append([4, scale, r["n"], r["failed"], r["peak"], r["sampled_gate"]])
    for key in ("campaign", "rejected", "new"):
        r = audit["reports"][key]
        reports.append([7, "0.01", r["n"], r["failed"], r["raw_peak"], r["all_passed"]])
    fields = ["plus", "minus", "base", "response", "percent_of_unconditional"]
    y = [{} for _ in range(4)]
    for line in rows(filename("tree_responses")):
        y[int(line["h"])][line["variable"]] = [float(line[k]) if line[k] else None for k in fields]
    validate(all(len(r) == 29 for r in y))
    for r in y:
        validate(
            abs(
                sum(
                    r[k][3]
                    for k in ("m", "wage_unit", "load_marginal", "adjust_now", "adjust_next", "capacity_net")
                )
                - r["P"][3]
            )
            < 1e-8
        )
    return {
        "y": y,
        "records": reports,
        "certificate": audit["policy_sha256"],
        "peak": audit["largest_raw_residual"],
        "tolerance": audit["threshold"],
        "rho": audit["spectral_radius"],
        "tree": [[r["h"], r["representatives"], r["full_histories"], r["raw_peak"]] for r in tree["levels"]],
        "counts": q["counts"],
        "dates": coverage,
        "months": months,
        "basis": q["commodity_basis"],
        "files": links,
        "lot": lot["arithmetic"],
        "ore": company["svolt"],
        "signals": scores,
        "mixing": linkscores,
        "compare": get("tree")["linear_comparison"],
    }


def render():
    contents = json.dumps(assemble(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    layout = TEMPLATE.read_text(encoding="utf8")
    validate(layout.count("/*SEALED_DATA*/") == 1)
    result = layout.replace("/*SEALED_DATA*/", contents.replace("<", "\\u003c"))
    validate(not re.search(r"(?i)(?:[a-z]:[\\/]users[\\/]|file:///|/home/|/users/|/desktop/)", result))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    path = p.parse_args().out
    validate(path.suffix.lower() == ".html")
    page = render()
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8", newline="\n") as out:
        out.write(page)
    print(sha(path))
