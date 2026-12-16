"""All one-step branches on preexisting exploratory paths and matched collateral signs."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .disk import PROVENANCE, frozen, load_policy, margins
from .record import (
    HERE,
    audit,
    check_hashes,
    fingerprints,
    finish,
    private_directory,
    read,
    require,
)

DESIGN = HERE / "stress_scope.json"
PLAN = read(DESIGN)
FILES = [Path(__file__).resolve(), HERE / "disk.py", DESIGN, *PROVENANCE]


def paths(m):
    rng = np.random.default_rng(PLAN["seed"])
    n = PLAN["months"]
    for i, seq in enumerate(rng.integers(0, m.branch_count, (PLAN["random_paths"], n))):
        yield "iid", i, seq
    for tag, first in (("constant_tight", 1), ("constant_loose", 0)):
        for i in range(first, 16, 2):
            yield tag, i // 2, np.full(n, i)


def follow(m, kind, index, seq):
    x = m.base.copy()
    x[:4] = m.eps[seq[0]] * np.array(m.p.shock_scales)
    s = m.unpack_state(x)
    c = None
    lines = []
    failures = []
    for t, sign_id in enumerate(seq):
        if t:
            s = frozen.next_state(s, c, m.eps[sign_id], m.p)
        c, raw, err = frozen.at_point(m, s)
        state = m.pack_state(s)
        domain = raw["domain_errors"]
        worst = max(raw["residuals"], key=lambda k: abs(raw["residuals"][k]), default="domain")
        scopes = margins(s, c, raw, m.p) if not domain else {}
        accepted = bool(raw["passed"] and err <= PLAN["settlement"] and scopes and min(scopes.values()) > 0)
        width = np.abs((state - m.base) / m.widths)
        line = dict(
            kind=kind,
            path=index,
            h=t,
            sign_index=int(sign_id),
            accepted=accepted,
            raw_max=raw["max_abs_residual"],
            largest=worst,
            domain="|".join(domain),
            settlement=err,
            scaled_radius=max(width),
            radius_index=int(width.argmax()),
            cI_deviation=c.consumption[1] / m.c0.consumption[1] - 1,
            P=c.spot,
            F=c.forward,
            **{
                k: scopes.get(k)
                for k in (
                    "inventory_gap",
                    "capacity",
                    "collateral",
                    "wealth",
                    "next_wealth",
                    "debt",
                    "consumption",
                    "J",
                )
            },
            **{f"state{i}": z for i, z in enumerate(state)},
        )
        lines.append(line)
        if not accepted:
            failures.append(
                {
                    "kind": kind,
                    "path": index,
                    "h": t,
                    "innovations": m.eps[seq[: t + 1]].astype(int).tolist(),
                    "states": [state.tolist()],
                    "raw": {k: float(v) for k, v in raw["residuals"].items() if abs(v) > PLAN["tolerance"]},
                    "largest": worst,
                    "domain": domain,
                    "settlement": float(err),
                }
            )
        if domain:
            break
    return lines, failures


def stats(items):
    good = [z for z in items if not z["domain"]]
    rejected = [z for z in items if not z["accepted"]]
    return {
        "visited": len(items),
        "paths": len({x["path"] for x in items}),
        "paths_with_failure": len({x["path"] for x in rejected}),
        "failures": len(rejected),
        "by_worst": dict(Counter(x["largest"] for x in rejected)),
        "min_h_failure": min((x["h"] for x in rejected), default=None),
        "first_h_by_path": {
            str(k): min((z["h"] for z in rejected if z["path"] == k), default=None)
            for k in sorted({z["path"] for z in items})
        },
        "domain_errors": sum(bool(x["domain"]) for x in items),
        "max_raw": max((float(x["raw_max"]) for x in good), default=None),
        "max_settlement": max(float(x["settlement"]) for x in items),
        "max_radius": max(float(x["scaled_radius"]) for x in items),
        "max_producer_consumption_deviation": max(abs(float(x["cI_deviation"])) for x in items),
        "min_slacks": {
            k: min((float(x[k]) for x in good), default=None)
            for k in ("inventory_gap", "capacity", "collateral", "next_wealth", "debt", "consumption", "J")
        },
    }


def run(m):
    records = []
    rejects = []
    for tag, i, draws in paths(m):
        block, bad = follow(m, tag, i, draws)
        records += block
        rejects += bad
    a, b = ([r for r in records if r["kind"] == "constant_" + key] for key in ("tight", "loose"))
    if len(a) == len(b):
        for x, y in zip(a, b, strict=True):
            require(x["h"] == y["h"] and x["path"] == y["path"], "Pair order")
            require(
                max(
                    abs(x[k] - y[k])
                    for k in ("P", "F", "J", "cI_deviation")
                    if x[k] is not None and y[k] is not None
                )
                < 2e-12,
                "Collateral sign effect",
            )
    return (
        records,
        rejects,
        {
            k: stats([r for r in records if r["kind"] == k])
            for k in ("iid", "constant_tight", "constant_loose")
        },
    )


def store(directory, rows, failures, info):
    from .record import digest, write_json

    f = directory / "failures.json"
    write_json(f, failures)
    info["failures_sha256"] = digest(f)
    return finish(directory, info, {"states.csv": rows})


def compute(folder, out):
    directory = private_directory(out)
    m, build = load_policy(folder)
    require(
        build["policy_sha256"] == PLAN["fixed_policy"]
        and m.risk_scale == PLAN["scale"]
        and frozen.TOL == PLAN["tolerance"],
        "Policy mismatch",
    )
    evidence, bad, summary = run(m)
    info = {
        "sha256_lf": fingerprints(FILES),
        "frozen_sha256": build["policy_sha256"],
        "scope": summary,
        "code_inputs": build["sha256_lf"],
        "seed": PLAN["seed"],
        "months": PLAN["months"],
        "all_signs_each_point": m.branch_count,
        "finite_original_gate": not bool(bad),
        "global_feasibility_claimed": False,
        "parameters_modified": False,
        "interpretation": "First sample is ordinary simulation, others are deliberate corner sequences. Constant positive vs negative collateral paths are not independent observations. Earlier tests remain unchanged.",
        "local_replay": "python -m scripts.lc_evidence.stress --frozen S7_FOLDER --out NEW",
    }
    return store(directory, evidence, bad, info)


def verify():
    r = read(audit("stress"))
    check_hashes(r, FILES)
    require(r["frozen_sha256"] == PLAN["fixed_policy"] and not r["parameters_modified"], "Policy")
    require(r["finite_original_gate"] == all(x["failures"] == 0 for x in r["scope"].values()), "Scope")
    return r


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    require((a.frozen is None) == (a.out is None), "Supply both paths or neither")
    r = compute(a.frozen, a.out) if a.frozen else verify()
    print(json.dumps({k: [s["visited"], s["failures"], s["max_raw"]] for k, s in r["scope"].items()}))
