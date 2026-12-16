"""Paired observation-date experiment for the Spring Festival sensitivity."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from price_link import CHECK, linked_matrix, schedules_for, update_covariance
from price_link import DESIGN as LINK
from release_clock import ROOT, calendar, ensure, load, read_csv
from release_signal import (
    CFG,
    HERE,
    D,
    H,
    J,
    K,
    build_schedules,
    filters,
    generate,
    inputs,
    risk,
)
from rounding_projection import integrated, rounding_terms
from spring_calendar import REPORT, SCHEDULE, digest, schedule, verify

PLAN = HERE / "spring_signal_design.json"
SPEC = json.loads(PLAN.read_text(encoding="utf8"))
EPS = SPEC["expected_score_tolerance"]
MC = SPEC["independent_check"]
PUBLIC = ROOT / "docs/validation"
BASE = PUBLIC / "lc_phase1_integrated_scores_20261216.csv"
LINK_BASE = PUBLIC / "lc_phase1_link_scores_20261216.csv"
SUFFIXES = ("scores", "mixing", "paired_mc")
EVIDENCE = PUBLIC / "lc_phase1_spring_signal_20261216.json"


def published(name):
    return PUBLIC / ("lc_phase1_spring_" + name + "_20261216.csv")


def dated_weights(index, g):
    schedules, info = build_schedules(index)
    selected = {k: a for k, a in schedules.items() if k[2] != "legacy"}
    weights, cells = filters(selected, info, g, g)
    ensure(all(c["zero_columns"] == 0 for c in cells), "Degenerate observation")
    return weights, selected, max(c["orthogonality"] for c in cells)


def nested(weights, expanded, old, new, g):
    ensure(set(weights) == set(expanded) == set(old) == set(new), "Inconsistent schedule")
    for key, wire in old.items():
        for t, ids in enumerate(wire):
            ensure(set(ids) <= set(new[key][t]), ("Non-nested", key, t))
            ensure(all(i % H <= t for i in new[key][t]), "Future monthly signal")
        a, b = weights[key], expanded[key]
        gain = risk(g, b) - risk(g, a)
        difference = b - a
        increase = ((g[:J, :J] @ difference) * difference).sum(axis=0).reshape(H, K).sum(axis=0)
        scale = g.diagonal()[J:].reshape(H, K).sum(axis=0)
        ensure(max(abs(gain - increase / scale)) < EPS and min(gain) > -EPS, ("Projection identity", key))


def reference_scores(matrix, digits):
    g0, tail, low = integrated(matrix, digits, CHECK["covariance_modes"])
    q = matrix[3 * H : 4 * H]
    mixed, _ = rounding_terms(q, 10.0 ** (-2 - digits), np.arange(D) % 7 < 4, CHECK["covariance_modes"])
    cross = q + mixed
    ensure(np.max(abs(update_covariance(matrix, g0, cross) - g0)) < 1e-16, "Quantization mismatch")
    base = load()
    alt = schedule(base)
    w, a, oa = dated_weights(base, g0)
    v, b, ob = dated_weights(alt, g0)
    nested(w, v, a, b, g0)
    old = {
        (int(t["hold"]), t["cutoff"], t["plan"], t["target"]): float(t["integrated_score"])
        for t in read_csv(BASE)
    }
    rows = []
    for k in w:
        direct = risk(g0, w[k])
        added = risk(g0, v[k])
        for j, target in enumerate(CFG["targets"]):
            ensure(abs(direct[j] - old[(*k, target)]) < EPS, "Baseline score")
            if k[1] == "0" and target == "e_m":
                ensure(abs(added[j]) < EPS, "Month-end leakage")
            if k[2] in ("PQ", "P", "PQ_round"):
                ensure(abs(direct[j] - added[j]) < EPS, "No proxy")
            rows.append(
                {
                    "hold": k[0],
                    "cutoff": k[1],
                    "plan": k[2],
                    "target": target,
                    "direct": direct[j],
                    "supplement": added[j],
                    "gain": added[j] - direct[j],
                }
            )
    audit = {
        "modes": CHECK["covariance_modes"],
        "tail_bound": float(tail),
        "minimum_scaled_eigenvalue": float(low),
        "normal_equation_max": float(max(oa, ob)),
        "dated_schedules": len(v),
    }
    return g0, cross, rows, audit


def paired(samples, a, b, theory, label):
    y = samples[:, J:]
    den = (y * y).reshape(len(y), H, K).sum(axis=1)

    def losses(w):
        return ((y - samples[:, :J] @ w) ** 2).reshape(len(y), H, K).sum(axis=1)

    spread = losses(a) - losses(b)
    estimate = spread.mean(axis=0) / den.mean(axis=0)
    se = (spread - estimate * den).std(axis=0, ddof=1) / np.sqrt(len(y)) / den.mean(axis=0)
    z = np.abs(estimate - theory) / (se + 1e-12)
    ensure(np.max(z) < MC["abs_z"], "Paired MC discrepancy")
    return [
        dict(**label, target=target, exact_gain=theory[j], paired_gain=estimate[j], mc_se=se[j], abs_z=z[j])
        for j, target in enumerate(CFG["targets"])
    ]


def mixing(matrix, digits, g0, cross):
    out = []
    observations = []
    direct = load()
    extended = schedule(direct)
    sd = LINK["reference_error_sd"]
    benchmark = {
        (t["form"], int(t["lag"]), float(t["gamma"]), t["cutoff"], t["target"]): t
        for t in read_csv(LINK_BASE)
        if t["price"] == "same_quote" and float(t["sd"]) == sd
    }
    for lag in LINK["lags"]:
        plans, info = schedules_for(lag, direct)
        plus, _ = schedules_for(lag, extended)
        initial = linked_matrix(matrix, "additive", "same_quote", lag, sd, 0.0)
        start = update_covariance(initial, g0, cross)
        first, _ = filters(plans, info, start, start)
        second, _ = filters(plus, info, start, start)
        nested(first, second, plans, plus, start)
        for form, gamma in product(LINK["forms"], LINK["grid"]):
            z = linked_matrix(matrix, form, "same_quote", lag, sd, gamma)
            g = update_covariance(z, g0, cross)
            a, _ = filters(plans, info, g, g)
            b, _ = filters(plus, info, g, g)
            nested(a, b, plans, plus, g)
            for k in plans:
                _, cutoff, name = k
                if name == LINK["reference_plan"]:
                    continue
                ref = risk(g, a[0, cutoff, LINK["reference_plan"]])
                correct, more = risk(g, a[k]), risk(g, b[k])
                fixed, naive = risk(g, first[k]), risk(g, second[k])
                label = {"form": form, "lag": lag, "gamma": gamma, "plan": name, "cutoff": cutoff}
                ensure(min(more - naive) > -EPS and min(more - ref) > -EPS, "Observation weights")
                for j, tgt in enumerate(CFG["targets"]):
                    old = benchmark[form, lag, gamma, cutoff, tgt]
                    observed = [float(old[key]) for key in ("without_M", "informed", "fixed")]
                    ensure(
                        max(abs(np.array([ref[j], correct[j], fixed[j]]) - observed)) < EPS,
                        "Price-link replay",
                    )
                    out.append(
                        dict(
                            **label,
                            target=tgt,
                            without_M=ref[j],
                            direct_informed=correct[j],
                            supplement_informed=more[j],
                            direct_fixed=fixed[j],
                            supplement_fixed=naive[j],
                            informed_gain=more[j] - correct[j],
                            fixed_gain=naive[j] - fixed[j],
                        )
                    )
                if (form, lag, name, cutoff) == (
                    MC["form"],
                    MC["lag"],
                    MC["plan"],
                    MC["cutoff"],
                ) and gamma in MC["gamma"]:
                    draws = generate(MC["seed"], MC["n"], z, digits)
                    for rule, wa, wb, delta in [
                        ("informed", a[k], b[k], more - correct),
                        ("fixed", first[k], second[k], naive - fixed),
                    ]:
                        observations.extend(paired(draws, wa, wb, delta, dict(**label, rule=rule)))
                    del draws
    ensure(len(out) == len(benchmark) == 320 and len(observations) == 24, "Scenario count")
    return out, observations


def provenance():
    paths = [Path(__file__), PLAN, BASE, LINK_BASE, REPORT, SCHEDULE]
    paths.extend(
        HERE / k
        for k in [
            "release_signal.py",
            "price_link.py",
            "spring_calendar.py",
            "rounding_projection.py",
            "release_clock.py",
            *SPEC["fixed_designs"],
        ]
    )
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def run(synthetic, out):
    ensure(not out.exists(), "Choose a new directory")
    verify()
    matrix, _, _, hashes = inputs(synthetic)
    digits = np.array([r["rate_decimals"] for r in calendar(load())[1:]], dtype=float)
    g, cross, changes, audit = reference_scores(matrix, digits)
    other, mc = mixing(matrix, digits, g, cross)
    audit.update(
        synthetic_inputs=hashes,
        seed=MC["seed"],
        paired_paths=MC["n"],
        score_rows=len(changes),
        linked_rows=len(other),
        simulation_comparisons=len(mc),
        max_abs_z=float(max(t["abs_z"] for t in mc)),
        structural_estimates=False,
        first_order_signal_only=True,
        sigma=CFG["sigma"],
        sha256_lf=provenance(),
    )
    ensure(len(changes) == 260, "Dated grid")
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in zip(SUFFIXES, (changes, other, mc), strict=True):
        path = out / published(name).name
        pd.DataFrame(rows).to_csv(
            path, encoding="utf-8-sig", index=False, lineterminator="\n", float_format="%.15g"
        )
        audit["sha256_lf"][published(name).relative_to(ROOT).as_posix()] = digest(path)
    with (out / EVIDENCE.name).open("x", encoding="utf8", newline="\n") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    return {k: audit[k] for k in ("score_rows", "linked_rows", "max_abs_z", "paired_paths")}


def inspect():
    verify()
    evidence = json.loads(EVIDENCE.read_text(encoding="utf8"))
    paths = provenance()
    paths.update({published(k).relative_to(ROOT).as_posix(): digest(published(k)) for k in SUFFIXES})
    ensure(paths == evidence["sha256_lf"], "Dated inputs")
    a, b, c = [read_csv(published(n)) for n in SUFFIXES]
    ensure([len(a), len(b), len(c)] == [260, 320, 24], "Incomplete public diagnostics")
    for row in a:
        gain = float(row["supplement"]) - float(row["direct"])
        ensure(abs(gain - float(row["gain"])) < EPS and gain > -EPS, "Invalid marginal score")
    for row in b:
        ensure(float(row["informed_gain"]) > -EPS, "Lost information")
        for mode in ("informed", "fixed"):
            ensure(
                abs(
                    float(row["supplement_" + mode])
                    - float(row["direct_" + mode])
                    - float(row[mode + "_gain"])
                )
                < EPS,
                "Linked score",
            )
    for row in c:
        distance = abs(float(row["exact_gain"]) - float(row["paired_gain"])) / (float(row["mc_se"]) + 1e-12)
        ensure(abs(distance - float(row["abs_z"])) < EPS and distance < MC["abs_z"], "Paired MC validation")
    return {"dated": len(a), "linked": len(b), "paired": len(c), "executed_simulation": False}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--synthetic", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if bool(args.synthetic) != bool(args.out):
        p.error("--synthetic and --out must be supplied together")
    print(json.dumps(run(args.synthetic, args.out) if args.out else inspect()))
