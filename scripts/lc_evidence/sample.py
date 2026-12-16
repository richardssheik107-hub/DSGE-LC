"""Draw frozen-policy histories and re-evaluate every one-step original condition."""

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .disk import PROVENANCE, frozen, load_policy, margins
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
    write_json,
)

DESIGN = HERE / "sample_scope.json"
PLAN = read(DESIGN)
FILES = [DESIGN, Path(__file__).resolve(), HERE / "disk.py", *PROVENANCE]
KINDS = ("iid", "demand", "cost")
MARGINS = ["inventory_gap", "capacity", "collateral", "wealth", "next_wealth", "debt", "consumption", "J"]


def assignment(kind, eps, shock_names):
    require(np.array_equal(eps, np.array(list(itertools.product([-1, 1], repeat=4)))), "Kernel order")
    if kind == "iid":
        task = PLAN[kind]
        for k, seed in enumerate(task["seeds"]):
            paths = np.random.default_rng(seed).integers(
                0, 16, size=(task["count_per_seed"], task["horizon"])
            )
            for i, seq in enumerate(paths):
                yield seed, k, i, 0, seq
        return
    task = PLAN["paired"]
    index = shock_names.index(task["targets"][kind])
    seed = task["seeds"][kind]
    rng = np.random.default_rng(seed)
    for k in range(max(task["groups"])):
        # Sort on the other three signs. Both arms restore all four signs at h=1.
        for i, other in enumerate(itertools.product([-1, 1], repeat=3)):
            future = rng.integers(0, 16, size=task["horizon"] - 1)
            for sign in [1, -1]:
                v = np.insert(other, index, sign)
                j = int(np.flatnonzero((eps == v).all(axis=1)).item())
                yield seed, k, i, sign, np.r_[j, future]


def observe(m, s, full):
    c, raw, err = frozen.at_point(m, s)
    domain = raw["domain_errors"]
    check = frozen.verify_reference(m, s, raw) if full and not domain else None
    worst = max(raw["residuals"], key=lambda k: abs(raw["residuals"][k]), default="domain")
    limit = margins(s, c, raw, m.p) if not domain else {k: None for k in MARGINS}
    accepted = bool(not domain and raw["passed"] and err <= PLAN["settlement"] and min(limit.values()) > 0)
    if not domain:
        require(len(raw["residuals"]) == 431 and raw["branch_count"] == 16, "Original conditions")
    diag = raw["diagnostics"]
    vals = dict(
        accepted=accepted,
        raw_max=raw["max_abs_residual"],
        worst=worst,
        settlement=err,
        independent=check,
        domain="|".join(domain),
        **limit,
        P=c.spot,
        F=c.forward,
        Q=c.q,
        I=c.inventory,
        C=c.commitment,
        K_e=diag.get("effective_capacity"),
        omega=1 / (1 + np.exp(-(np.log(m.p.omega_bar / (1 - m.p.omega_bar)) + s.z[0]))),
        m=m.p.m_bar * np.exp(s.z[1]),
        flexible=c.flexible,
        committed=s.commitment_prev,
        expected_spot=diag.get("mean_future_spot"),
        variance=diag.get("variance_future_spot"),
        basis=c.forward - c.spot,
        premium=diag.get("risk_premium"),
        premium_cov=diag.get("premium_from_covariance_and_collateral"),
        H_I=c.positions[0],
        H_D=c.positions[1],
        H_F=c.positions[2],
        cI_rel=c.consumption[1] / m.c0.consumption[1] - 1,
        cF_rel=c.consumption[3] / m.c0.consumption[3] - 1,
        **{f"state{j}": v for j, v in enumerate(m.pack_state(s))},
    )
    return c, vals, raw


def follow(m, kind, index, spec):
    seed, group, i, sign, seq = spec
    x = m.base.copy()
    x[:4] = m.eps[seq[0]] * m.p.shock_scales
    s = m.unpack_state(x)
    c = None
    rows = []
    bad = []
    for h, j in enumerate(seq):
        if h:
            s = frozen.next_state(s, c, m.eps[j], m.p)
        rec = {
            "kind": kind,
            "seed": seed,
            "group": group,
            "path": i,
            "arm": sign,
            "h": h,
            "innovation": int(j),
        }
        c, d, raw = observe(m, s, (index * len(seq) + h) % 211 == 0)
        rows.append({**rec, **d})
        if not d["accepted"]:
            bad.append(
                {
                    **rec,
                    "full_sequence": m.eps[seq].astype(int).tolist(),
                    "state": s.as_dict(),
                    "decision": c.as_dict(),
                    "raw": {k: float(v) for k, v in raw["residuals"].items() if abs(v) > PLAN["tolerance"]},
                    "settlement": float(d["settlement"]),
                    "domain": raw["domain_errors"],
                    "worst": d["worst"],
                }
            )
        if d["domain"]:
            break
    return rows, bad


def stats(rows, planned):
    complete = [v for v in rows if not v["domain"]]
    bad = [v for v in rows if not v["accepted"]]
    direct = [v["independent"] for v in complete if v["independent"] is not None]
    return {
        "visited": len(rows),
        "planned": planned,
        "domain": len(rows) - len(complete),
        "failures": len(bad),
        "failed_histories": len({(v["group"], v["path"], v["arm"]) for v in bad}),
        "earliest_h": min((v["h"] for v in bad), default=None),
        "by_worst": dict(Counter(v["worst"] for v in bad)),
        "max_raw": float(max(v["raw_max"] for v in complete)),
        "max_settlement": float(max(v["settlement"] for v in complete)),
        "checks": len(direct),
        "max_independent": float(max(direct, default=0.0)),
        "minima": {k: float(min(v[k] for v in complete)) for k in MARGINS},
        "range_cI_rel": [float(f(v["cI_rel"] for v in complete)) for f in (min, max)],
        "finite_gate": not bad and len(rows) == planned,
    }


def blockwise(tasks, path_fn, hashes, cache=None):
    """Completed blocks are optional, private and bound to this code and policy."""
    for start in range(0, len(tasks), 16):
        chunk = tasks[start : start + 16]
        file = cache / f"block_{start:04d}.json" if cache else None
        key = {"sources": hashes, "first": start, "sequences": [[*t[:-1], t[-1].tolist()] for t in chunk]}
        if file and file.exists():
            record = read(file)
            require(
                record["key"] == key
                and digest(file) == file.with_suffix(".sha256").read_text(encoding="ascii"),
                "Checkpoint mismatch",
            )
            yield record["rows"], record["bad"]
            continue
        output = []
        fails = []
        for j, spec in enumerate(chunk):
            rows, bad = path_fn(start + j, spec)
            output.extend(rows)
            fails.extend(bad)
        if file:
            write_json(file, {"key": key, "rows": output, "bad": fails})
            with file.with_suffix(".sha256").open("x", encoding="ascii") as f:
                f.write(digest(file))
        yield output, fails


def compute(folder, out, kind, cache=None):
    directory = private_directory(out)
    m, build = load_policy(folder)
    hashes = fingerprints(FILES)
    require(
        build["policy_sha256"] == PLAN["policy"]
        and tuple(m.p.shock_scales) == (PLAN["scale"],) * 4
        and m.branch_count == 16
        and np.all(m.prob == 1 / 16)
        and frozen.TOL == PLAN["tolerance"],
        "Kernel or inputs",
    )
    tasks = list(assignment(kind, m.eps, m.p.shock_names))
    rows = []
    failures = []

    def run(index, spec):
        return follow(m, kind, index, spec)

    for index, (lines, bad) in enumerate(blockwise(tasks, run, hashes, cache)):
        rows.extend(lines)
        failures.extend(bad)
        print(kind, (index + 1) * 16, len(tasks), len(rows), len(failures), flush=True)
    require(
        hashes == fingerprints(FILES) and digest(folder / "policy.npz") == PLAN["policy"], "Inputs changed"
    )
    names = [directory / "failures.json", directory / "history.csv"]
    write_json(names[0], failures)
    report = {
        "sha256_lf": hashes,
        "policy": PLAN["policy"],
        "kind": kind,
        "trajectories": len(tasks),
        "outcomes_per_state": 16,
        "tolerance": frozen.TOL,
        "code_inputs": build["sha256_lf"],
        "failures_sha256": digest(names[0]),
        **stats(rows, sum(len(t[-1]) for t in tasks)),
        "estimated": False,
        "global_claim": False,
    }
    return finish(directory, report, {"history.csv": rows})


def combine(directory):
    reports = {}
    for kind in KINDS:
        d = directory / kind
        rec = read(d / "audit.json")
        check_hashes(rec, FILES)
        require(
            rec["policy"] == PLAN["policy"]
            and rec["kind"] == kind
            and rec["failures_sha256"] == digest(d / "failures.json")
            and rec["local_sha256"]["history.csv"] == digest(d / "history.csv"),
            "Unexpected shard",
        )
        reports[kind] = rec
    result = {
        "sha256_lf": fingerprints(FILES),
        "design": PLAN,
        "parts": reports,
        "allow_failed_path_deletion": False,
        "global_solution": False,
    }
    write_json(directory / "audit.json", result)
    return result


def verify():
    data = read(audit("sample"))
    check_hashes(data, FILES)
    require(data["design"] == PLAN and set(data["parts"]) == set(KINDS), "Sampling plan")
    for k, r in data["parts"].items():
        check_hashes(r, FILES)
        spec = PLAN["iid" if k == "iid" else "paired"]
        n = (
            len(spec["seeds"]) * spec["count_per_seed"]
            if k == "iid"
            else spec["pairs_per_group"] * max(spec["groups"]) * 2
        )
        require(
            r["planned"] == n * spec["horizon"]
            and r["trajectories"] == n
            and r["policy"] == PLAN["policy"],
            "Sample size",
        )
        require(
            r["finite_gate"]
            == (
                r["failures"] == 0
                and r["planned"] == r["visited"]
                and r["domain"] == 0
                and r["max_raw"] <= PLAN["tolerance"]
                and r["max_settlement"] <= PLAN["settlement"]
                and min(r["minima"].values()) > 0
            ),
            "Gate",
        )
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--frozen", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--part", choices=KINDS)
    cli.add_argument("--cache", type=Path, help="Optional external directory for interrupted path blocks")
    a = cli.parse_args()
    if a.cache:
        from .record import ROOT

        require(a.part and a.out and not a.cache.resolve().is_relative_to(ROOT), "External cache per part")
    if a.out is None:
        require(a.frozen is None and a.part is None, "Incomplete replay")
        record = verify()
    elif a.part:
        require(a.frozen is not None, "Missing policy")
        record = compute(a.frozen, a.out / a.part, a.part, a.cache / a.part if a.cache else None)
    else:
        require(a.frozen is not None, "Missing policy")
        for k in KINDS:
            if not (a.out / k / "audit.json").is_file():
                compute(a.frozen, a.out / k, k)
        record = combine(a.out)
    print(
        json.dumps(
            {
                k: [v["visited"], v["failures"], v["max_raw"]]
                for k, v in record.get("parts", {"part": record}).items()
            }
        )
    )
