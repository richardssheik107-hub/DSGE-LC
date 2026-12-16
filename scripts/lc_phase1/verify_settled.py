"""Read-only revalidation of local outputs and portable published provenance."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from check_settled import (
    ARCHIVE,
    PLAN,
    ROOT,
    TOL,
    fingerprint,
    identities,
    load_frozen,
    require,
)

DOC = ROOT / "docs/validation/lc_phase1_settled_20261216.json"
FOLDER = Path(__file__).resolve().parent


def digest(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def guard(doc):
    b, r = doc["build"], doc["validation"]
    require(b["sha256_lf"] == identities(), "source hash")
    require(digest(ARCHIVE) == r["prior_states_sha256_lf"], "Q4 states")
    require(digest(FOLDER / "check_settled.py") == r["validation_sha256_lf"], "audit code")
    require(digest(Path(__file__)) == doc["verification_sha256_lf"], "verifier code")
    require(b["sigma"] == PLAN["scale"] and b["policy_sha256"] == r["policy_sha256"], "policy")
    require(b["parameters_changed"] == 0 and not b["loaded_history_for_fitting"], "defaults")
    require(
        r["branches"] == 16 and r["threshold"] == TOL and r["evaluated_states"] == 7062, "incomplete report"
    )
    require(not r["global_or_invariant_domain_proved"] and not r["history_fitted"], "scope")
    require(r["failures"] == sum(s["failed"] for s in r["reports"].values()), "failure count")
    require(r["largest_raw_residual"] == max(s["raw_peak"] for s in r["reports"].values()), "peak")
    gate = True
    for tag, n in [("campaign", 2839), ("rejected", 2823), ("new", 1400)]:
        s = r["reports"][tag]
        require(s["n"] == n and sum(v["n"] for v in s["groups"].values()) == n, tag)
        require(s["direct_reference_comparisons"] > 0 and s["maximum_scalar_difference"] < 2e-12, tag)
        ok = (
            s["conditions"] == 431
            and s["failed"] == s["domain"] == 0
            and s["raw_peak"] <= TOL
            and s["maximum_settlement_gap"] <= PLAN["settlement_error_limit"]
            and min(s["minimum"].values()) > 0.0
        )
        require(ok == s["all_passed"], tag)
        gate = gate and ok
    require(r["sampled_gate"] == (gate and r["spectral_radius"] <= PLAN["spectral_limit"]), "gate label")


def inspect(folder):
    _, b = load_frozen(folder / "policies")
    path = folder / "validation"
    r = json.loads((path / "report.json").read_text(encoding="utf8"))
    for name, sha in r["output_sha256"].items():
        require(fingerprint(path / name) == sha, name)
    for name, s in r["reports"].items():
        with (path / (name + "_cases.csv")).open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        nbad = sum(t["passed"] != "True" for t in rows)
        with (path / (name + "_failures.jsonl")).open(encoding="utf8") as f:
            require(sum(1 for x in f) == nbad == s["failed"], name)
        require(len(rows) == s["n"] and sum(t["domain"] == "True" for t in rows) == s["domain"], name)
        require(max(float(t["max_abs"] or 0.0) for t in rows) == s["raw_peak"], name)
        eq = json.loads((path / (name + "_equations.json")).read_text(encoding="utf8"))
        require(len(eq) == 431 and max(eq.values()) == s["raw_peak"], "condition coverage")
    data = {"build": b, "validation": r, "verification_sha256_lf": digest(Path(__file__))}
    guard(data)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path)
    args = p.parse_args()
    saved = json.loads(DOC.read_text(encoding="utf8"))
    guard(saved)
    old = saved["validation"]
    output = {
        "portable": True,
        "historical_states": old["evaluated_states"],
        "stored_sample_gate": old["sampled_gate"],
        "files_checked": False,
        "independent_solve_executed_by_this_command": False,
    }
    if args.folder:
        run = inspect(args.folder)["validation"]
        for key in ("sampled_gate", "failures", "branches", "threshold"):
            require(old[key] == run[key], key)
        for key in ("spectral_radius", "largest_raw_residual"):
            require(abs(old[key] - run[key]) < 1e-10, key)
        output.update(
            files_checked=True,
            policy_identical=old["policy_sha256"] == run["policy_sha256"],
            outputs_identical=old["output_sha256"] == run["output_sha256"],
        )
    print(json.dumps(output))


if __name__ == "__main__":
    main()
