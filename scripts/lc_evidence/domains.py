"""Matched and fresh trajectories for the frozen candidate. Original signs and thresholds."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import collocate, projection, sample
from .record import (
    HERE,
    ROOT,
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

SPEC = HERE / "domains_scope.json"
PLAN = read(SPEC)
FILES = list(
    dict.fromkeys([*sample.FILES, *projection.FILES, SPEC, Path(__file__).resolve(), audit("projection")])
)
PARTS = (*sample.KINDS, *("fresh_" + x for x in sample.KINDS), "corners")


def draws(kind, eps, names):
    if kind == "corners":
        for i in range(16):
            yield 0, i % 2, i // 2, 0, np.full(sample.PLAN["paired"]["horizon"], i)
    elif kind in sample.KINDS:
        yield from sample.assignment(kind, eps, names)
    elif kind == "fresh_iid":
        spec = sample.PLAN["iid"]
        for group, seed in enumerate(PLAN["holdout"]["iid"]):
            signs = np.random.default_rng(seed).integers(16, size=(spec["count_per_seed"], spec["horizon"]))
            for j, row in enumerate(signs):
                yield seed, group, j, 0, row
    else:
        task = kind.removeprefix("fresh_")
        spec = sample.PLAN["paired"]
        index = names.index(spec["targets"][task])
        seed = PLAN["holdout"][task]
        rand = np.random.default_rng(seed)
        plus = np.flatnonzero(eps[:, index] == 1)
        minus = np.flatnonzero(eps[:, index] == -1)
        require(
            np.array_equal(np.delete(eps[plus], index, axis=1), np.delete(eps[minus], index, axis=1)),
            "Unbalanced signs",
        )
        for group in range(max(spec["groups"])):
            for j, (p, q) in enumerate(zip(plus, minus, strict=True)):
                future = rand.integers(0, 16, size=spec["horizon"] - 1)
                yield seed, group, j, 1, np.r_[p, future]
                yield seed, group, j, -1, np.r_[q, future]


def size(kind):
    if kind == "corners":
        return 16, sample.PLAN["paired"]["horizon"]
    if kind.endswith("iid"):
        task = sample.PLAN["iid"]
        return len(task["seeds"]) * task["count_per_seed"], task["horizon"]
    task = sample.PLAN["paired"]
    return 2 * max(task["groups"]) * task["pairs_per_group"], task["horizon"]


def prefix(rows, kind):
    n, t = size(kind)
    output = []
    for h in PLAN["check_h"]:
        if h >= t:
            continue
        group = [r for r in rows if r["h"] <= h]
        valid = [r for r in group if not r["domain"]]
        bad = sum(not r["accepted"] for r in group)
        output.append(
            {
                "h": h,
                "maximum": float(max(r["raw_max"] for r in valid)),
                "rejected": bad,
                "visited": len(group),
                "passed": (not bad and len(group) == (h + 1) * n),
            }
        )
    return output


def run(source, policy, output, kind, cache=None):
    out = private_directory(output / kind)
    hashes = fingerprints(FILES)
    m, info = collocate.load(source, policy)
    require(
        info == projection.verify()["policy"]
        and sample.frozen.TOL == sample.PLAN["tolerance"] == projection.PLAN["tolerance"]
        and sample.PLAN["settlement"] == projection.PLAN["settlement"]
        and np.all(m.prob == 1 / 16),
        "Unverified policy",
    )
    tasks = list(draws(kind, m.eps, m.p.shock_names))
    n, t = size(kind)
    require(len(tasks) == n and all(len(v[-1]) == t for v in tasks), "Design")

    def follow(k, spec):
        return sample.follow(m, kind, k, spec)

    rows = []
    failures = []
    for j, (v, b) in enumerate(sample.blockwise(tasks, follow, hashes, cache / kind if cache else None)):
        rows += v
        failures += b
        print(kind, 16 * (j + 1), len(rows), len(failures), flush=True)
    require(
        hashes == fingerprints(FILES)
        and digest(policy / "offset.npy") == info["offset_sha256"]
        and digest(policy / "raw/rational.npz") == info["parent"]["rational"],
        "Changed policy",
    )
    write_json(out / "failures.json", failures)
    report = {
        "sha256_lf": hashes,
        "policy": digest(policy / "policy.json"),
        "kind": kind,
        "failures_sha256": digest(out / "failures.json"),
        "trajectories": n,
        "months": t,
        "checks_by_horizon": prefix(rows, kind),
        **sample.stats(rows, n * t),
    }
    return finish(out, report, {"history.csv": rows})


def combine(folder):
    hashes = fingerprints(FILES)
    reports = {}
    for k in PARTS:
        path = folder / k
        info = read(path / "audit.json")
        check_hashes(info, FILES)
        require(
            info["kind"] == k
            and info["local_sha256"]["history.csv"] == digest(path / "history.csv")
            and digest(path / "failures.json") == info["failures_sha256"],
            "Incomplete shard",
        )
        reports[k] = info
    require(len({v["policy"] for v in reports.values()}) == 1, "Mixed policies")
    result = {
        "sha256_lf": hashes,
        "plan": PLAN,
        "policy": projection.verify()["policy"],
        "parts": reports,
        "fresh_samples_passed": all(v["finite_gate"] for k, v in reports.items() if k.startswith("fresh_")),
        "old_sequences_passed": all(reports[k]["finite_gate"] for k in sample.KINDS),
        "all_constant_sequences_passed": reports["corners"]["finite_gate"],
        "stationary_distribution": False,
        "formal_estimation": False,
        "global_verification": False,
    }
    write_json(folder / "audit.json", result)
    return result


def verify():
    data = read(audit("domains"))
    check_hashes(data, FILES)
    require(
        data["policy"] == projection.verify()["policy"]
        and data["plan"] == PLAN
        and set(data["parts"]) == set(PARTS),
        "Scope",
    )
    for k, v in data["parts"].items():
        check_hashes(v, FILES)
        n, t = size(k)
        require(
            v["trajectories"] == n
            and v["months"] == t
            and v["planned"] == n * t
            and v["checks"] > 0
            and v["max_independent"] < 2.0e-12,
            "Sample",
        )
        require(
            v["finite_gate"]
            == (
                v["visited"] == v["planned"]
                and v["failures"] == v["domain"] == 0
                and min(v["minima"].values()) > 0
                and v["max_raw"] <= sample.PLAN["tolerance"]
                and v["max_settlement"] <= sample.PLAN["settlement"]
            ),
            "Gate",
        )
        require(v["checks_by_horizon"][-1]["passed"] == v["finite_gate"], "End of horizon")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["frozen", "policy", "out", "cache"]:
        parser.add_argument("--" + arg, type=Path)
    parser.add_argument("--part", choices=PARTS)
    a = parser.parse_args()
    if not a.out:
        require(not a.frozen and not a.policy and not a.part, "Incomplete input")
        report = verify()
    else:
        require(
            a.frozen and a.policy and (not a.cache or not a.cache.resolve().is_relative_to(ROOT)), "Paths"
        )
        if a.part:
            report = run(a.frozen, a.policy, a.out, a.part, a.cache)
        else:
            for part in PARTS:
                if not (a.out / part / "audit.json").is_file():
                    run(a.frozen, a.policy, a.out, part, a.cache)
            report = combine(a.out)
    print(
        json.dumps(
            {
                k: [x["visited"], x["failures"], x["max_raw"]]
                for k, x in report.get("parts", {"one": report}).items()
            }
        )
    )
