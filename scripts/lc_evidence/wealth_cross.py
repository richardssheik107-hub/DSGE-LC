"""Matched-state scalar checks after policy validation, not a new path experiment.

Take all rejected parent states ('fixed'), every A rejection in the reversal
and released-prefix experiments, and one maximum raw residual per IID block.
Selection depends on the observed policies. Counts are not failure rates.
"""
from copy import copy
from decimal import localcontext
from pathlib import Path

import numpy as np

from . import wealth_paths as paths
from . import wealth_projection as wp
from .disk import frozen, margins
from .euler_precision import E35, dec, discount
from .record import check_hashes, digest, read, require, rows

FILES = list(dict.fromkeys([Path(__file__).resolve(), *paths.FILES]))
KINDS = ("fixed", "turn", "release", "iid")


def selected(folder, tag, metadata):
    """Inspect the verified CSV, cross-check rejected equations against the failure log."""
    source = folder / tag
    require(read(source / "audit.json") == metadata and metadata["tag"] == tag, "Shard")
    require(digest(source / "failures.json") == metadata["failures_sha256"], "Failed-state log")
    failed = read(source / "failures.json")
    failures = {(r["kind"], r["path"], r["arm"], r["h"]): r["raw"] for r in failed}
    table = rows(source / "history.csv", metadata["local_sha256"]["history.csv"])
    require(len(failures) == len(failed) == sum(v["failures"] for v in metadata["stats"].values()),
            "Missing rejection")
    for kind in KINDS:
        if kind not in metadata["stats"]:
            continue
        group = [r for r in table if r["kind"] == kind]
        stats = metadata["stats"][kind]
        require(len(group) == stats["visited"] and not stats["domain"], "Undefined scalar inputs")
        rejected = [r for r in group if r["accepted"] == "False"]
        require(len(rejected) == stats["failures"], "Rejection total")
        if kind == "iid":
            # First in storage order breaks exact ties.
            group = [max(group, key=lambda r: float(r["raw_max"]))]
            require(float(group[0]["raw_max"]) == stats["max_raw"], "IID extremum")
        elif kind != "fixed":
            group = rejected
        for r in group:
            key = (kind, int(r["path"]), int(r["arm"]), int(r["h"]))
            require((key in failures) == (r["accepted"] == "False"), "Rejection identity")
            yield r, failures.get(key)


def scalar(model, s):
    """Capture one current and sixteen successor choices inside LocalProjection.audit."""
    m = copy(model)
    trace = []

    def controls(flat, states):
        x = np.atleast_2d(states)
        require(flat is None and len(x) == 1, "Only single-state evaluations allowed")
        levels, positions, err = m.adjusted(x)
        out = m.recover(x, levels, positions)
        trace.append((frozen.unpack(m, out, 0), float(np.max(abs(err)))))
        return out

    m.controls = controls
    raw = m.audit(None, s, paths.PLAN["raw"])
    require(len(trace) == 17 and not raw["domain_errors"] and len(raw["residuals"]) == 431,
            "Scalar comparison requires defined conditions and sixteen successors")
    current = trace[0][0]
    settle = max(v for _, v in trace)
    slack = min(margins(s, current, raw, m.p).values())
    passed = raw["passed"] and slack > 0 and settle <= paths.PLAN["settlement"]
    eq = raw["residuals"]
    require(current.debt_multipliers[1] == 0 and np.all(m.prob == 1 / 16), "E35.I branch")
    q = 1 / current.gross_rate
    gamma = m.p.gamma[1]
    require(int(gamma) == gamma, "Integer curvature")
    with localcontext() as ctx:
        ctx.prec = 60
        cp = [dec(c.consumption[1]) for c, _ in trace[1:]]
        high = discount(dec(q), dec(m.p.beta), dec(current.consumption[1]), cp, int(gamma))
        gap = float(abs(high - dec(eq[E35[1]])))
        expected = float(dec(q) - high)
    require(gap < 2e-14, "High-precision bond Euler summation")
    return {
        "passed": bool(passed), "max_raw": float(raw["max_abs_residual"]),
        "worst": max(eq, key=lambda k: abs(eq[k])), "settlement": settle, "min_slack": float(slack),
        "q_bond": float(q), "cI": float(current.consumption[1]), "expected_sdf_I": expected,
        "euler_I": float(eq[E35[1]]), "decimal_I": float(high), "decimal_gap": gap,
    }, eq


def compare(old, new, r, rejected_raw):
    x = np.array([float(r[f"state{i}"]) for i in range(17)])
    s = old.unpack_state(x)
    require(np.array_equal(old.pack_state(s), x) and np.array_equal(new.pack_state(s), x),
            "Different inherited state")
    a, _ = scalar(old, s)
    b, eq = scalar(new, s)
    require(b["passed"] == (r["accepted"] == "True"), "Scalar vs stored gate")
    differences = [abs(b["max_raw"] - float(r["raw_max"])), abs(b["settlement"] - float(r["settlement"]))]
    differences.extend(abs(eq[k] - float(r[k])) for k in E35)
    if rejected_raw is not None:
        require(set(rejected_raw) == set(eq), "Missing rejected equations")
        differences.extend(abs(rejected_raw[k] - eq[k]) for k in eq)
    gap = float(max(differences))
    require(gap < 2e-12, "Scalar vs stored conditions")
    return {
        "kind": r["kind"], **{k: int(r[k]) for k in ("seed", "group", "path", "arm", "h", "innovation")},
        "scalar_gap": gap,
        **{f"old_{k}": v for k, v in a.items()}, **{f"new_{k}": v for k, v in b.items()},
    }


def summarize(data):
    return {
        "n": len(data),
        "old_passed": sum(r["old_passed"] for r in data),
        "new_passed": sum(r["new_passed"] for r in data),
        "both_failed": sum(not r["old_passed"] and not r["new_passed"] for r in data),
        "new_only_failed": sum(r["old_passed"] and not r["new_passed"] for r in data),
        "old_only_failed": sum(not r["old_passed"] and r["new_passed"] for r in data),
        **{f"{side}_max_raw": max((r[f"{side}_max_raw"] for r in data), default=None)
           for side in ("old", "new")},
        "max_scalar_gap": max((r["scalar_gap"] for r in data), default=None),
        "max_decimal_gap": max((r[f"{side}_decimal_gap"] for r in data for side in ("old", "new")),
                               default=None),
    }


def run(src, pol, rule, validation):
    """Refuse partial validation runs. All paths are input Paths; no on-disk changes."""
    index = read(validation / "index.json")
    check_hashes(index, paths.FILES)
    old = wp.original(src, pol)
    new, info = wp.load(src, pol, rule)
    require(index["plan"] == paths.PLAN and index["policy"] == info and old.p == new.p,
            "Policy or economic inputs")
    jobs = {f"{kind}_{group:03d}": len(draws) * paths.T for kind, group, _, draws in paths.jobs()}
    require(set(jobs) == set(index["parts"]), "Incomplete validation")
    records = []
    for tag, n in jobs.items():
        meta = index["parts"][tag]
        require(meta["policy"] == info["weights"] and meta["planned"] == n
                and meta["stats"][tag.split("_")[0]]["visited"] == n, "Incomplete block")
        records.extend(compare(old, new, r, raw) for r, raw in selected(validation, tag, meta))
    groups = {kind: summarize([r for r in records if r["kind"] == kind]) for kind in KINDS}
    require(groups["fixed"]["n"] == paths.domains.verify()["parts"]["corners"]["failures"]
            and groups["fixed"]["old_passed"] == 0
            and groups["iid"]["n"] == sum(t.startswith("iid_") for t in jobs), "Coverage")
    summary = {
        "groups": groups, "overall": summarize(records),
        "selection": "All original fixed rejects, A's turn/release rejects and the first raw maximum "
                     "in each IID block. Same inherited state; each policy makes its own choices and "
                     "transitions. No full path comparison, no population rates.",
        "scalar_gap_scope": "A's stored maximum, settlement and four Euler residuals; all 431 "
                            "residuals for logged rejections. Decimal checks sum the same binary "
                            "policy levels at precision 60 and do not re-solve the model.",
    }
    return summary, records
