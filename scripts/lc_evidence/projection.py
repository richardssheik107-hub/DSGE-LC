"""Separate chart diagnostics, original conditions and a frozen rational candidate."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import chart_build, collocate, rational
from .disk import frozen, load_policy, margins
from .record import (
    HERE,
    audit,
    check_hashes,
    digest,
    fingerprints,
    finish,
    private_directory,
    read,
    require,
    rows,
)

DESIGN = HERE / "projection_scope.json"
PLAN = read(DESIGN)
FILES = [*collocate.FILES, HERE / "chart_build.py", Path(__file__).resolve(), DESIGN, audit("stress")]


def states(folder):
    data = rows(folder / "states.csv", read(audit("stress"))["local_sha256"]["states.csv"])
    selected = [r for r in data if r["kind"] == "constant_tight" and int(r["h"]) in PLAN["months"]]
    require(len(selected) == 8 * len(PLAN["months"]), "Stress points")
    return [
        (
            int(r["path"]),
            int(r["h"]),
            np.array([float(r[f"state{i}"]) for i in range(17)]),
            float(r["raw_max"]),
        )
        for r in selected
    ]


def assess(name, m, spec):
    k, h, x, prior = spec
    s = m.unpack_state(x)
    c, raw, err = frozen.at_point(m, s)
    domain = raw["domain_errors"]
    if not domain:
        require(len(raw["residuals"]) == 431 and raw["branch_count"] == 16, "Missing branch")
    gate = bool(raw["passed"] and err <= PLAN["settlement"] and min(margins(s, c, raw, m.p).values()) > 0)
    if h >= 0 and name == "S7":
        require(abs(raw["max_abs_residual"] - prior) < 1.0e-12, "Reference mismatch")
    eq = raw["residuals"]
    return {
        "policy": name,
        "path": k,
        "h": h,
        "accepted": gate,
        "domain": "|".join(domain),
        "settlement": err,
        "raw": raw["max_abs_residual"],
        "worst": max(eq, key=lambda key: abs(eq[key]), default="domain"),
        "bond_I": eq.get("E35.bond_euler_WID[1]"),
        "bond_F": eq.get("E35.bond_euler_F"),
        "consumption_I": c.consumption[1],
        "consumption_F": c.consumption[3],
        "price": c.spot,
    }


def checks(m):
    """Independent check of the 16 simultaneous decisions against 16 scalar evaluations."""
    points = []
    for sign in m.eps:
        x = m.base.copy()
        x[:4] = m.p.shock_scales * sign
        points.append(x)
    simultaneous = m.controls(None, np.array(points))
    solo = [m.controls(None, x) for x in points]
    errors = {
        k: float(abs(v - np.concatenate([s[k] for s in solo])).max()) for k, v in simultaneous.items()
    }
    require(max(errors.values()) < 2e-12, "Pair reuse vs direct evaluation")
    require(
        np.all(simultaneous["collateral"][1::2] > simultaneous["collateral"][::2]), "Collateral sign lost"
    )
    return max(errors.values())


def inspect(name, m, reference, points):
    own = assess(name, m, (-2, -2, m.base, None))
    anchor = assess(name, m, (-1, -1, reference.base, None))
    tested = [assess(name, m, p) for p in points]
    admissible = [r for r in tested if not r["domain"]]
    summary = {
        "n": len(tested),
        "passed": sum(r["accepted"] for r in tested),
        "domain_failures": len(tested) - len(admissible),
        "max_raw_when_defined": float(max(r["raw"] for r in admissible)),
        "max_settlement": float(max(r["settlement"] for r in tested)),
        "own_center": None if own["domain"] else float(own["raw"]),
        "common_anchor": None if anchor["domain"] else float(anchor["raw"]),
        "max_simultaneous_gap": checks(m),
        "terminal_passes": sum(int(r["accepted"]) for r in tested if r["h"] == 68),
    }
    print(name, summary["passed"], summary["max_raw_when_defined"], flush=True)
    return [own, anchor, *tested], summary


def compute(source, stress, charts, policy, out):
    directory = private_directory(out)
    points = states(stress)
    original, origin = load_policy(source)
    corrected, info = collocate.load(source, policy)
    raw, base = rational.load_frozen(source, policy / "raw")
    require(
        origin["policy_sha256"] == PLAN["source_policy"]
        and base["rational"] == PLAN["rational_digest"]
        and info["offset_sha256"] == PLAN["offset_digest"]
        and frozen.TOL == PLAN["tolerance"],
        "Wrong candidate",
    )
    records = []
    summaries = {}
    chart_digests = {}
    for name, m in [("S7", original), ("R7", raw), (PLAN["candidate"], corrected)]:
        local, summaries[name] = inspect(name, m, original, points)
        records += local
    for name, i in PLAN["centers"].items():
        chart, build = chart_build.load_chart(charts / name)
        require(
            build["transfer"] == [0.0, i, 0.0]
            and build["order"] == 7
            and chart.p == original.p
            and build["portfolio_residual"] < 1e-7
            and max(stat["linear_solve_error"] for stat in build["stats"]) < 1.0e-12,
            "Chart",
        )
        chart_digests[name] = {
            "coefficients": build["policy_sha256"],
            "details": digest(charts / name / "chart.json"),
        }
        local, summaries[name] = inspect(name, chart, original, points)
        records += local
    report = {
        "sha256_lf": fingerprints(FILES),
        "design": PLAN,
        "policy": info,
        "charts": chart_digests,
        "profiles": summaries,
        "validation_claim": False,
        "economic_inputs_changed": False,
        "policy_selector": False,
        "in_sample_only": True,
        "construction": [
            "python -m scripts.lc_evidence.chart_build --id 0 VALUE 0 --out CHARTS/NAME (each entry in centers)",
            "python -m scripts.lc_evidence.collocate --frozen S7 --out CANDIDATE",
            "python -m scripts.lc_evidence.projection --frozen S7 --stress STRESS --charts CHARTS --policy CANDIDATE --out NEW",
        ],
    }
    return finish(directory, report, {"共同状态.csv": records})


def verify():
    rec = read(audit("projection"))
    check_hashes(rec, FILES)
    require(
        rec["design"] == PLAN and not rec["validation_claim"] and not rec["economic_inputs_changed"],
        "Scope",
    )
    require(
        rec["policy"]["offset_sha256"] == PLAN["offset_digest"]
        and rec["policy"]["parent"]["rational"] == PLAN["rational_digest"]
        and rec["policy"]["parent"]["coefficient_gap"] < 1e-13,
        "Identity",
    )
    require(set(rec["profiles"]) == {"S7", "R7", "R7C", *PLAN["centers"]}, "Missing comparison")
    require(
        all(
            s["n"] == len(PLAN["months"]) * 8 and s["max_simultaneous_gap"] < 2e-12
            for s in rec["profiles"].values()
        ),
        "Points",
    )
    return rec


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    args = ["frozen", "stress", "charts", "policy", "out"]
    for arg in args:
        cli.add_argument("--" + arg, type=Path)
    a = cli.parse_args()
    paths = [getattr(a, k) for k in args]
    require(all(paths) or not any(paths), "Missing path")
    info = compute(*paths) if all(paths) else verify()
    print(json.dumps({k: s["passed"] for k, s in info["profiles"].items()}))
