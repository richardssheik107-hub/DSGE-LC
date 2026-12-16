"""Separate reported annual plant ratios from an industry-survey sensitivity."""

import argparse
import json
import re
import subprocess
from itertools import product
from pathlib import Path

import numpy as np

from . import feed, mix, origin, usage
from .record import (
    HERE,
    ROOT,
    audit,
    check_hashes,
    close,
    digest,
    fingerprints,
    finish,
    private_directory,
    read,
    require,
)

SRC = ROOT / "references/lc_evidence_route_20261216.json"
SPEC = HERE / "technology_scope.json"
PLAN = read(SPEC)
FILES = [*mix.FILES, HERE / "mix.py", audit("mix"), SRC, SPEC, Path(__file__).resolve()]
NOTES = read(SRC)
COLUMNS = ["LFP", "LCO", "LMO", "ordinary"]
TOL = PLAN["tolerance"]


def source_check(folder):
    paths = {}
    for k, meta in NOTES["documents"].items():
        p = folder / meta["file"]
        require(p.stat().st_size == meta["bytes"] and digest(p) == meta["sha256"], "Input file")
        paths[k] = p
    article = paths["SMM_MET"].read_text(encoding="utf8")
    terms = [
        "生产一吨磷酸铁锂消耗工业级/电池级碳酸锂",
        "生产一吨钴酸锂消耗电池级碳酸锂",
        "生产一吨锰酸锂消耗工业级碳酸锂",
        "生产一吨5系及5系以下的三元材料消耗电池级碳酸锂",
    ]
    for k, label in zip(COLUMNS, terms, strict=True):
        require(label + str(NOTES["SMM_MET_direct"][k]) + "吨" in article, "Published entry " + k)
    require(
        "部分6系材料生产用电池级碳酸锂，部分6系材料生产用电池级氢氧化锂" in article, "Alternative salts"
    )
    out = subprocess.check_output(
        ["pdftotext", "-f", "196", "-l", "196", "-layout", "-enc", "UTF-8", str(paths["TL_2021"]), "-"]
    )
    parse = re.sub(r"\s+", "", out.decode("utf8"))
    usage.in_rows(
        parse,
        "TL",
        [
            "三元材料领域各系列产品的差异",
            "3系前驱体、碳酸5系前驱体、碳酸6系前驱体、碳酸8系前驱体、氢",
            "锂锂锂/氢氧化锂氧化锂",
            "1-1-195",
        ],
    )


def factors():
    r = usage.build()["direct_LC_ranges"]
    labels = {t: np.array([r[k][i] for k in COLUMNS]) for i, t in enumerate(["issuer_low", "issuer_high"])}
    labels["survey"] = np.array([NOTES["SMM_MET_direct"][k] for k in COLUMNS])
    require(
        np.all(labels["issuer_low"] < labels["issuer_high"])
        and np.all(labels["issuer_high"] < labels["survey"]),
        "Coefficient envelope",
    )
    return labels


def matrix(c):
    return np.array([[r["lfp"], r["lco"], r["lmo"], r["ncm333"] + r["ncm523"]] for r in c], float)


def gap_share(q, x, y):
    diff = (y - x) * q.sum(axis=0)
    close(float(diff.sum()), float((q @ y - q @ x).sum()), TOL)
    require(min(diff) > 0, "Channel changes")
    return {k: float(v) for k, v in zip(COLUMNS, diff / diff.sum(), strict=True)}


def cases(m, z, options, setting):
    evidence = []
    ins = {}
    for key, w in options.items():
        tonnes = z @ w
        for h, timing in origin.PLAN["timings"]:
            row, checks = m.interval(tonnes, h, timing)
            shrink = tonnes[h:] if timing == "trimmed" else tonnes
            if row["feasible"]:
                close(
                    sum(checks["lower"]["assigned_foreign"]) * m.scale,
                    float(row["lower"] * sum(shrink)),
                    TOL,
                )
            if key == "survey":
                ins[h, timing] = row
            evidence.append(
                {
                    **setting,
                    "case": key,
                    "lag": h,
                    "begin": timing,
                    "end_to_end_output_ratio": float(sum(tonnes) / (m.scale * sum(m.q))),
                    "end_to_end_use_ratio": float(sum(tonnes) / (m.scale * sum(m.a))),
                    **row,
                }
            )
    limits = []
    for h, k in product(mix.PLAN["lags"], range(len(COLUMNS))):
        other = {}
        for key in ("issuer_low", "survey"):
            w = options[key].copy()
            w[k] = 0
            bound, _ = mix.limits(m, z @ w, z[:, k], h, False, False)
            a = bound["fraction"]
            if a is not None:
                require(a < 1 - TOL, "Insufficient search interval")
                trial = m.interval(z @ w + a * z[:, k], h)[0]
                require(trial["feasible"] and trial["lower"] <= TOL, "Check frontier")
            other[key] = a
            limits.append(
                {
                    **setting,
                    "lag": h,
                    "variable": COLUMNS[k],
                    "others": key,
                    "threshold": a,
                    "gap": bound["max_gap"],
                    "certificate": bound["tight_indices"],
                }
            )
        lo = other["survey"]
        hi = other["issuer_low"]
        require(lo is None or (hi is not None and lo <= hi + TOL), "Monotonicity")
        v = ins[h, "inside"]
        require(
            (lo is not None and lo + TOL >= options["survey"][k]) == (v["feasible"] and v["lower"] <= TOL),
            "Domestic route frontier",
        )
    return evidence, limits


def summarize(rows, limits):
    result = []
    thresholds = []
    for win in feed.PLAN["periods"]:
        sample = feed.subset(rows, window=win)
        for key, (lag, edge) in product(("issuer_low", "issuer_high", "survey"), origin.PLAN["timings"]):
            z = {"lag": lag, "begin": edge, "case": key}
            part = feed.subset(sample, **z)
            result.append(
                {
                    "window": win,
                    **z,
                    **origin.range_stats(part),
                    **{
                        v: [min(r[v] for r in part), max(r[v] for r in part)]
                        for v in ["end_to_end_output_ratio", "end_to_end_use_ratio"]
                    },
                }
            )
        for k, h in product(COLUMNS, mix.PLAN["lags"]):
            idx = {"window": win, "variable": k, "lag": h}
            selected = feed.subset(limits, **idx)
            require(len(selected) == 8, "Input coverage")
            v = {}
            for name, lbl in [("permissive", "issuer_low"), ("restrictive", "survey")]:
                a = [j["threshold"] for j in selected if j["others"] == lbl and j["threshold"] is not None]
                v[name] = [min(a), max(a)] if a else None
                v[name + "_count"] = len(a)
            thresholds.append({**idx, **v})
    return result, thresholds


def compute(home, sources, out):
    source_check(sources)
    mix.verify()
    options = factors()
    shares = {}
    comparisons = []
    limits = []
    for spec, flows, c in origin.input_records(home):
        m = origin.Origin(*flows)
        z = matrix(c)
        for k, tag in enumerate(["issuer_low", "issuer_high"]):
            b, l, _ = feed.basket(c, feed.PLAN["intensity"][k])
            require(np.max(abs(z @ options[tag] - b - l)) <= TOL, "Product bridge")
        current = gap_share(z, options["issuer_low"], options["survey"])
        win = spec["window"]
        if win in shares:
            require(current == shares[win], "No output or timing in product arithmetic")
        shares[win] = current
        results, bounds = cases(m, z, options, spec)
        comparisons.extend(results)
        limits.extend(bounds)
    summary, intervals = summarize(comparisons, limits)
    report = {
        "sha256_lf": fingerprints(FILES),
        "menu": PLAN,
        "cases": len(comparisons),
        "threshold_count": len(limits),
        "summary": summary,
        "intervals": intervals,
        "contributions": shares,
        "coefficient_order": COLUMNS,
        "coefficients": {k: v.tolist() for k, v in options.items()},
        "error": max(max(v["max_gap"] for v in comparisons), max(x["gap"] for x in limits)),
        "common_vendor_possible": True,
        "current_national_coefficients": False,
        "shock_effects": False,
        "recommendation": "Seek actual carbonate consumed, separately from purchases, stock accumulation and hydroxide. Prefer contemporaneous physical input/output and process-specific timing. No data variant selected on fit.",
    }
    verify_info(report)
    return finish(
        private_directory(out),
        report,
        {"alternative.csv": comparisons, "coefficient_thresholds.csv": limits},
    )


def verify_info(r):
    check_hashes(r, FILES)
    require(
        r["menu"] == PLAN
        and r["cases"] == 240
        and r["threshold_count"] == 384
        and r["error"] < TOL
        and len(r["intervals"]) == 48
        and len(r["summary"]) == 60,
        "Summary",
    )
    require(r["coefficients"] == {k: v.tolist() for k, v in factors().items()}, "Ratios")
    for item in r["contributions"].values():
        close(sum(item.values()), 1.0, 1.0e-12)
        require(list(item) == COLUMNS and min(item.values()) > 0, "By input")
    for item in r["summary"]:
        require(
            item["scheduled"] == 4 and item["possible"] == item["strict_positive"] + item["includes_zero"],
            "Ledger",
        )
    require(
        r["common_vendor_possible"] and not r["current_national_coefficients"] and not r["shock_effects"],
        "Reading",
    )


def verify():
    result = read(audit("technology"))
    verify_info(result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("home", "sources", "out"):
        cli.add_argument("--" + arg, type=Path)
    ns = cli.parse_args()
    args = [ns.home, ns.sources, ns.out]
    require(all(args) or not any(args), "Supply all paths")
    data = compute(*args) if all(args) else verify()
    print(json.dumps(data["contributions"]["book"]))
