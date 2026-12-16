"""Paired full-branch response summaries. No history selection or parameter inference."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from model.dsge.parameters import Parameters

from . import domains, sample
from .record import (
    HERE,
    VERIFY,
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

SCOPE = HERE / "response_scope.json"
PLAN = read(SCOPE)
FILES = [
    Path(__file__).resolve(),
    SCOPE,
    audit("domains"),
    *domains.FILES,
    audit("branch"),
    HERE / "branch.py",
    VERIFY / "lc_evidence_branch_20261216.csv",
]
LAW = Parameters()
H = sample.PLAN["paired"]["horizon"]
N = sample.PLAN["paired"]["pairs_per_group"]
G = max(PLAN["stages"])
TOL = PLAN["identity_tolerance"]


def capital_weights(horizon, p=LAW):
    weights = np.zeros(horizon)
    for j in range(p.construction_lag, horizon):
        elapsed = j - p.construction_lag
        active = p.ramp_weights[elapsed] if elapsed < len(p.ramp_weights) else 1.0
        weights[j] = (1.0 - p.depreciation) ** elapsed * active
    return weights


def cube(table, kind):
    n, t = domains.size(kind)
    require(len(table) == n * t and n == G * N * 2 and t == H, "Incomplete history")
    cols = PLAN["levels"]
    out = np.empty((G, N, 2, H, len(cols)))
    names = LAW.shock_names
    kernel = np.array(list(itertools.product([-1, 1], repeat=4)))
    draws = list(domains.draws(kind, kernel, names))
    require(len(draws) == n, "Wrong assignments")
    for j, (seed, group, path, arm, seq) in enumerate(draws):
        for h in range(H):
            r = table[j * H + h]
            require(
                (
                    int(r["seed"]),
                    int(r["group"]),
                    int(r["path"]),
                    int(r["arm"]),
                    int(r["h"]),
                    int(r["innovation"]),
                )
                == (seed, group, path, arm, h, int(seq[h]))
                and r["kind"] == kind,
                "Pairing or timing",
            )
            require(r["accepted"] in ("True", "False") and not r["domain"], "Invalid observation")
            out[group, path, int(arm < 0), h] = [float(r[k]) for k in cols]
    require(np.isfinite(out).all(), "Nonfinite observation")
    return {k: out[..., i] for i, k in enumerate(cols)}


def accounting(data, kind):
    def gap(y):
        return y[:, :, 0] - y[:, :, 1]

    L = capital_weights(H)
    fitted = np.array([np.convolve(L, d)[:H] for d in gap(data["J"]).reshape(-1, H)]).reshape(G, N, H)
    tests = {
        "mass": data["Q"] - data["flexible"] - data["committed"],
        "inventory": data["I"],
        "carry_commitment": data["committed"][..., 1:] - data["C"][..., :-1],
        "initial_commitment": gap(data["committed"])[..., 0],
        "pipeline": gap(data["K_e"]) - fitted,
        "net_positions": data["H_I"] + data["H_D"] + data["H_F"],
        "risk": data["expected_spot"] - data["F"] - data["premium"],
        "basis": data["F"] - data["P"] - data["basis"],
        "other_current": gap(data["m" if kind.endswith("demand") else "omega"])[..., 0],
    }
    if kind.endswith("demand"):
        logit = np.log(data["omega"] / (1.0 - data["omega"]))
        tests["target_state"] = gap(logit) - 2 * LAW.shock_scales[0] * LAW.shock_persistence[
            0
        ] ** np.arange(H)
    else:
        tests["target_state"] = gap(np.log(data["m"])) - 2 * LAW.shock_scales[1] * LAW.shock_persistence[
            1
        ] ** np.arange(H)
    checks = {k: float(abs(v).max()) for k, v in tests.items()}
    require(
        max(checks.values()) < TOL and data["inventory_gap"].min() > 0 and data["collateral"].min() > 0,
        "Accounting discrepancy",
    )
    checks["maximum_covariance_check"] = float(abs(data["premium"] - data["premium_cov"]).max())
    require(checks["maximum_covariance_check"] <= sample.PLAN["tolerance"], "E27 discrepancy")
    return checks


def integrate(x, ng):
    groups = x[:ng].mean(axis=1)
    require(groups.shape == (ng, 2, H), "Group shape")
    half = 0.5 * (groups[:, 0] - groups[:, 1])
    mean = half.mean(axis=0)
    plus, minus = groups.mean(axis=0)
    base = 0.5 * (plus + minus)
    require(float(np.max(abs(mean - (plus - base)))) < TOL, "Base identity")
    se = half.std(axis=0, ddof=1) / np.sqrt(ng) if ng > 1 else None
    require(np.ptp(half[:, 0]) < TOL, "Impact must integrate exactly")
    return plus, minus, base, mean, se


def summarize(data, kind):
    records = []
    for label, x in data.items():
        for g in PLAN["stages"]:
            plus, minus, base, delta, se = integrate(x, g)
            if label in PLAN["percent"]:
                require(base.min() > 1.0e-14, "Unsafe denominator")
            for t in range(H):
                records.append(
                    {
                        "panel": kind,
                        "groups": g,
                        "pairs": g * N,
                        "variable": label,
                        "h": t,
                        "M_plus": float(plus[t]),
                        "M_minus": float(minus[t]),
                        "M_base": float(base[t]),
                        "response": float(delta[t]),
                        "mc_se": None if se is None else float(se[t]),
                        "percent_of_base": float(100 * delta[t] / base[t])
                        if label in PLAN["percent"]
                        else None,
                        "share_pp": float(100 * delta[t]) if label == "omega" else None,
                        "below_raw_tolerance": bool(abs(delta[t]) <= sample.PLAN["tolerance"]),
                    }
                )
    return records


def profile(records, kind):
    # Comparisons between cumulative stages intentionally reuse shocks. Between-stream
    # differences below use independent samples and the same numerical policy.
    stats = []
    for label in PLAN["levels"]:
        by_size = {
            n: [r for r in records if r["variable"] == label and r["groups"] == n] for n in PLAN["stages"]
        }
        last = by_size[G]
        y = np.array([r["response"] for r in last])
        j = int(np.argmax(abs(y)))
        for n, chunk in by_size.items():
            z = np.array([r["response"] for r in chunk])
            stats.append(
                {
                    "panel": kind,
                    "variable": label,
                    "groups": n,
                    "pairs": n * N,
                    "change_to_final": float(abs(z - y).max()),
                    "max_abs_response": float(abs(z).max()),
                    "peak_absolute_h": int(np.argmax(abs(z))),
                    "peak_at_final": float(z[j]),
                    "peak_mc_se": max(r["mc_se"] for r in chunk) if n > 1 else None,
                }
            )
    return stats


def pair_comparison(data):
    results = []
    by_id = {(r["panel"], r["variable"], r["h"]): r for r in data if r["groups"] == G}
    for kind in PLAN["targets"]:
        for label in PLAN["levels"]:
            diff = []
            peaks = []
            ses = []
            for t in range(H):
                a = by_id[kind, label, t]
                b = by_id["fresh_" + kind, label, t]
                diff.append(a["response"] - b["response"])
                peaks.append(b["response"])
                ses.append(np.hypot(a["mc_se"], b["mc_se"]))
            require(abs(diff[0]) < TOL, "Impact disagreement")
            maxdiff = float(np.max(abs(np.array(diff))))
            size = float(np.max(abs(np.array(peaks))))
            results.append(
                {
                    "target": kind,
                    "variable": label,
                    "impact_difference": diff[0],
                    "maximum_level_gap": maxdiff,
                    "maximum_joint_se": float(max(ses)),
                    "reference_peak": size,
                    "maximum_gap_over_peak": maxdiff / size if size > sample.PLAN["tolerance"] else None,
                }
            )
    return results


def against_tree(aggregates, parent):
    from . import branch

    check = branch.verify()
    require(
        check["finite_pass"] and check["frozen"] == parent["parts"]["fresh_cost"]["policy"],
        "Wrong comparison",
    )
    benchmark = {
        (r["target"], int(r["h"]), r["variable"]): float(r["response"]) for r in rows(branch.SAVED)
    }
    results = []
    for item in aggregates:
        if item["groups"] != G or item["h"] > 3:
            continue
        panel = item["panel"]
        field = item["variable"]
        key = (
            panel.removeprefix("fresh_"),
            item["h"],
            "from_covariance" if field == "premium_cov" else field,
        )
        if key not in benchmark:
            continue
        true = benchmark[key]
        error = item["response"] - true
        se = item["mc_se"]
        if item["h"] == 0:
            require(abs(error) < TOL, "Impact differs from exact kernel")
        results.append(
            {
                "panel": panel,
                "variable": field,
                "h": item["h"],
                "response": item["response"],
                "finite_sum": true,
                "gap": error,
                "mc_se": se,
                "gap_in_se": error / se if se > TOL else None,
            }
        )
    require(len(results) == 4 * 4 * (len(PLAN["levels"]) - 4), "Cross-check size")
    return results


def compute(histories, out):
    directory = private_directory(out)
    parent = domains.verify()
    require(read(histories / "audit.json") == parent, "Wrong candidate run")
    output = []
    convergence = []
    parts = {}
    for k in PLAN["targets"]:
        for tag in (k, "fresh_" + k):
            rec = parent["parts"][tag]
            table = rows(histories / tag / "history.csv", rec["local_sha256"]["history.csv"])
            require(len(table) == rec["visited"] == rec["planned"] and not rec["domain"], "Unsafe to pool")
            data = cube(table, tag)
            checks = accounting(data, tag)
            integrated = summarize(data, tag)
            convergence += profile(integrated, tag)
            output += integrated
            parts[tag] = {
                "eligible": rec["finite_gate"],
                "n": rec["visited"],
                "errors": rec["failures"],
                "maximum": rec["max_raw"],
                "checks": checks,
            }
    comparisons = pair_comparison(output)
    exact = against_tree(output, parent)
    fresh = [
        {"eligible": parts[r["panel"]]["eligible"], **r}
        for r in output
        if r["panel"].startswith("fresh_") and r["groups"] == G
    ]
    reference = [r for r in fresh if r["h"] in PLAN["points"]]

    def brief(name):
        x = [r for r in fresh if r["panel"] == "fresh_" + name]
        v = {}
        for label in PLAN["levels"]:
            series = [r for r in x if r["variable"] == label]
            peak = max(series, key=lambda r: abs(r["response"]))
            v[label] = {
                "impact": series[0]["response"],
                "impact_pct": series[0]["percent_of_base"],
                "absolute_peak_h": peak["h"],
                "signed_peak": peak["response"],
                "peak_mc_se": peak["mc_se"],
                "final": series[-1]["response"],
                "below_tolerance_all_h": all(r["below_raw_tolerance"] for r in series),
            }
        return v

    result = {
        "sha256_lf": fingerprints(FILES),
        "spec": PLAN,
        "parts": parts,
        "pairs_per_shock": G * N,
        "months": H,
        "impact_kernel": 16,
        "policy_sha256": parent["parts"]["fresh_cost"]["policy"],
        "panel_eligible": all(r["eligible"] for r in parts.values()),
        "all_constant_sign_stress_passed": parent["all_constant_sequences_passed"],
        "outside_certified_market_estimation": True,
        "actual_estimates": False,
        "summary": {k: brief(k) for k in PLAN["targets"]},
        "exact_comparisons": len(exact),
        "max_impact_gap": float(max(abs(r["gap"]) for r in exact if r["h"] == 0)),
        "independent_checks": [
            r for r in comparisons if r["variable"] in ["P", "F", "Q", "C", "K_e", "J", "premium", "basis"]
        ],
        "scope": "One initial state, signs at the configured synthetic scale and these specific finite draws only. Zero inventory branch with strict gap. Monte Carlo errors do not include numerical, parameter or specification error. Accounting contributions are not separately identified mechanisms.",
    }
    return finish(
        directory,
        result,
        {
            "全阶段配对响应.csv": output,
            "两批随机数对照.csv": comparisons,
            "模拟重复次数.csv": convergence,
            "独立样本响应.csv": fresh,
            "关键时点.csv": reference,
            "前四期全树对照.csv": exact,
        },
    )


PUBLISHED = VERIFY / "lc_evidence_response_20261216.csv"


def verify():
    r = read(audit("response"))
    check_hashes(r, FILES)
    require(r["spec"] == PLAN and r["pairs_per_shock"] == G * N and r["months"] == H, "Design")
    require(r["panel_eligible"] == all(v["eligible"] for v in r["parts"].values()), "No dropped failures")
    require(digest(PUBLISHED, True) == r["local_sha256"]["独立样本响应.csv"], "Public synthetic table")
    t = rows(PUBLISHED)
    require(len(t) == len(PLAN["levels"]) * H * 2, "Incomplete table")
    index = {(z["panel"], z["variable"], int(z["h"])): z for z in t}
    require(len(t) == len(index), "Duplicate rows")
    for target in PLAN["targets"]:
        group = "fresh_" + target
        for h in range(H):
            for k in PLAN["levels"]:
                entry = index[group, k, h]
                plus, minus, base, y = [
                    float(entry[u]) for u in ("M_plus", "M_minus", "M_base", "response")
                ]
                require(
                    abs(base - 0.5 * (plus + minus)) < TOL and abs(y - 0.5 * (plus - minus)) < TOL,
                    "Response",
                )
                require((entry["eligible"] == "True") == r["parts"][group]["eligible"], "Incorrect gate")
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--histories", type=Path)
    cli.add_argument("--out", type=Path)
    a = cli.parse_args()
    require(bool(a.histories) == bool(a.out), "Need both folders")
    result = compute(a.histories, a.out) if a.out else verify()
    print(json.dumps(result["parts"]))
