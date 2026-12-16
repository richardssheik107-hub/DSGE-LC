"""Balanced sign contrasts at every index of the fixed finite experiment.

The four joint demand/cost outcomes have the same prefix and suffix. All
states are checked, even those before the contrast and those in a failed path.
"""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import collocate, domains, sample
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

SPEC = HERE / "sign_scope.json"
PLAN = read(SPEC)
FILES = [*domains.FILES, audit("domains"), SPEC, Path(__file__).resolve()]
T = PLAN["months"]
G = PLAN["blocks_per_date"]
SEED = PLAN["seed"]
N = G * 16
ARMS = np.array(PLAN["arms"])
KERNEL = np.array(list(itertools.product([-1, 1], repeat=4)))
SHARDS = tuple(range(5))


def sequences(t):
    require(0 <= t < T, "Target month")
    rng = np.random.default_rng([SEED, t])
    for group, other in itertools.product(range(G), range(4)):
        seq = rng.integers(16, size=T)
        for arm in range(4):
            codes = seq.copy()
            codes[t] = 4 * arm + other
            yield SEED, t * G + group, other, arm, codes


def naming(index):
    return "split" + str(index)


def part(input_args):
    source, policy, root, index = input_args
    key = naming(index)
    out = private_directory(root / key)
    hashes = fingerprints(FILES)
    m, info = collocate.load(source, policy)
    ref = domains.verify()
    require(
        info == ref["policy"]
        and digest(policy / "policy.json") == PLAN["policy"]
        and ref["parts"]["fresh_iid"]["policy"] == PLAN["policy"]
        and sample.frozen.TOL == sample.PLAN["tolerance"]
        and T == sample.PLAN["iid"]["horizon"],
        "Unverified configuration",
    )
    require(
        np.array_equal(m.eps, KERNEL)
        and np.all(m.prob == 1 / 16)
        and list(m.p.shock_names[:2]) == PLAN["targets"]
        and np.array_equal(ARMS, KERNEL[::4, :2]),
        "Innovation order",
    )
    times = list(range(index, T, len(SHARDS)))
    output = []
    failures = []
    summaries = []
    for t in times:
        block = []
        for j, spec in enumerate(sequences(t)):
            rows, bad = sample.follow(m, "date" + str(t), t * N + j, spec)
            block += rows
            failures += bad
        summaries.append({"t": t, **sample.stats(block, N * T)})
        output += block
        print(key, "target", t, len(block), "cumulative failures", len(failures), flush=True)
    require(
        hashes == fingerprints(FILES)
        and digest(policy / "policy.json") == PLAN["policy"]
        and digest(policy / "offset.npy") == info["offset_sha256"]
        and digest(policy / "raw/rational.npz") == info["parent"]["rational"],
        "Frozen inputs",
    )
    write_json(out / "failures.json", failures)
    result = {
        "sha256_lf": hashes,
        "policy": PLAN["policy"],
        "index": index,
        "times": times,
        "failures_sha256": digest(out / "failures.json"),
        "trajectories": len(times) * N,
        "dates": summaries,
        **sample.stats(output, len(times) * N * T),
    }
    finish(out, result, {"history.csv": output})
    return key


def validate_piece(piece, index):
    check_hashes(piece, FILES)
    expected = list(range(index, T, len(SHARDS)))
    require(
        piece["index"] == index
        and piece["times"] == expected
        and [row["t"] for row in piece["dates"]] == expected
        and piece["trajectories"] == len(expected) * N
        and piece["planned"] == len(expected) * N * T
        and piece["policy"] == PLAN["policy"],
        "Design",
    )
    for a in ("visited", "planned", "failures", "checks", "domain", "failed_histories"):
        require(piece[a] == sum(x[a] for x in piece["dates"]), a)
    for v in [piece, *piece["dates"]]:
        require(v["checks"] > 0 and v["max_independent"] < 2e-12, "Independent spot-check")
        require(
            v["finite_gate"]
            == (
                v["visited"] == v["planned"]
                and v["failures"] == v["domain"] == 0
                and min(v["minima"].values()) > 0
                and v["max_raw"] <= sample.PLAN["tolerance"]
                and v["max_settlement"] <= sample.PLAN["settlement"]
            ),
            "Gate identity",
        )
    require(piece["finite_gate"] == all(v["finite_gate"] for v in piece["dates"]), "Complete dates")


def summarize(parts):
    require(set(parts) == {naming(k) for k in SHARDS}, "Missing partitions")
    for k in SHARDS:
        validate_piece(parts[naming(k)], k)
    values = list(parts.values())
    return {
        "sha256_lf": fingerprints(FILES),
        "design": PLAN,
        "policy": PLAN["policy"],
        "parts": parts,
        "groups_per_month": G,
        "observed_periods": T,
        "paths": N * T,
        "planned": N * T * T,
        "visited": sum(z["visited"] for z in values),
        "failures": sum(z["failures"] for z in values),
        "max_raw": max(z["max_raw"] for z in values),
        "max_settlement": max(z["max_settlement"] for z in values),
        "checks": sum(z["checks"] for z in values),
        "minima": {k: min(z["minima"][k] for z in values) for k in sample.MARGINS},
        "all_dates_passed": all(z["finite_gate"] for z in values),
        "independent_paths_claimed": False,
        "real_data_estimated": False,
        "global_claim": False,
    }


def verify():
    r = read(audit("sign_history"))
    require(r == summarize(r["parts"]), "Audit mismatch")
    require(domains.verify()["parts"]["fresh_iid"]["policy"] == r["policy"], "Parent rule changed")
    return r


def collect(out):
    parts = {}
    for k in SHARDS:
        name = naming(k)
        d = out / name
        item = read(d / "audit.json")
        require(
            item["local_sha256"]["history.csv"] == digest(d / "history.csv")
            and item["failures_sha256"] == digest(d / "failures.json"),
            "Incomplete split",
        )
        parts[name] = item
    result = summarize(parts)
    write_json(out / "audit.json", result)
    return result


def compute(frozen, policy, out, workers):
    directory = private_directory(out)
    routes = [(frozen, policy, directory, k) for k in SHARDS]
    with ProcessPoolExecutor(max_workers=min(len(SHARDS), workers)) as tasks:
        done = list(tasks.map(part, routes))
    require(done == [naming(k) for k in SHARDS], "All dates required")
    return collect(directory)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("frozen", "policy", "out"):
        cli.add_argument("--" + k, type=Path)
    cli.add_argument("--workers", type=int, default=1)
    a = cli.parse_args()
    paths = [a.frozen, a.policy, a.out]
    require(all(paths) or not any(paths), "Incomplete paths")
    rec = compute(*paths, a.workers) if all(paths) else verify()
    print(
        json.dumps({k: rec[k] for k in ("planned", "visited", "failures", "max_raw", "all_dates_passed")})
    )
