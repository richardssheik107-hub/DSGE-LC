"""Independent whole-path validation at the same horizon as the corner histories."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binom

from . import collocate, domains, sample
from .record import (
    HERE,
    audit,
    check_hashes,
    close,
    digest,
    fingerprints,
    finish,
    private_directory,
    read,
    require,
    write_json,
)

SPEC = HERE / "horizon_scope.json"
PLAN = read(SPEC)
FILES = [*domains.FILES, HERE / "domains.py", audit("domains"), SPEC, Path(__file__).resolve()]
T = PLAN["months"]
N = PLAN["per_seed"]


def paths(seed):
    return np.random.default_rng(seed).integers(16, size=(N, T))


def upper(n, k, tail):
    require(n > 0 and 0 <= k <= n and 0 < tail < 1, "Binomial domain")
    if k == n:
        return 1.0
    v = brentq(lambda p: float(binom.cdf(k, n, p)) - tail, 0.0, 1.0, xtol=2.0e-15)
    close(float(binom.cdf(k, n, v)), tail, 2.0e-12)
    if not k:
        close(v, 1 - tail ** (1 / n), 1e-14)
    return float(v)


def trajectory(rows, seed, index, stop):
    segment = [r for r in rows if r["h"] <= stop]
    usable = [r for r in segment if not r["domain"]]
    bad = [r for r in segment if not r["accepted"]]
    require(
        [r["h"] for r in segment] == list(range(len(segment))) and (len(segment) == stop + 1 or bad),
        "Censoring",
    )
    require(usable, "At least one valid observation per path")
    worst = max(usable, key=lambda r: r["raw_max"])
    return {
        "seed": seed,
        "index": index,
        "stop": stop,
        "n": len(segment),
        "passed": not bad and len(segment) == stop + 1,
        "first": bad[0]["h"] if bad else None,
        "count": len(bad),
        "maximum": worst["raw_max"],
        "h": worst["h"],
        "equation": worst["worst"],
        "worst_wealth": min(r["wealth"] for r in usable),
        "min_cI": min(r["cI_rel"] for r in usable),
        "max_cI": max(r["cI_rel"] for r in usable),
        "min_cF": min(r["cF_rel"] for r in usable),
        "max_cF": max(r["cF_rel"] for r in usable),
    }


def part(task):
    source, policy, folder, k = task
    label = f"block{k}"
    target = private_directory(folder / label)
    m, info = collocate.load(source, policy)
    require(
        info == domains.verify()["policy"]
        and digest(policy / "policy.json") == PLAN["policy"]
        and sample.PLAN["tolerance"] == PLAN["tolerance"] == sample.frozen.TOL
        and PLAN["settlement"] == sample.PLAN["settlement"]
        and np.all(m.prob == 1 / 16),
        "Policy",
    )
    seed = PLAN["seeds"][k]
    sequences = paths(seed)
    all_rows = []
    failures = []
    curves = []
    for i, seq in enumerate(sequences):
        block, bad = sample.follow(m, "independent", N * k + i, (seed, k, i, 0, seq))
        curves.extend(trajectory(block, seed, i, h) for h in PLAN["ends"])
        all_rows.extend(block)
        failures.extend(bad)
    write_json(target / "failures.json", failures)
    stats = sample.stats(all_rows, N * T)
    require(
        stats["failures"] == len(failures)
        and stats["failed_histories"] == sum(not r["passed"] for r in curves if r["stop"] == T - 1),
        "History count",
    )
    rec = {
        "sha256_lf": fingerprints(FILES),
        "policy": PLAN["policy"],
        "seed": seed,
        "failures_sha256": digest(target / "failures.json"),
        **stats,
    }
    finish(target, rec, {"history.csv": all_rows, "path_summary.csv": curves})
    print(label, len(all_rows), len(failures), flush=True)
    return label, rec, curves


def summarize(parts):
    require(list(parts) == [f"block{k}" for k in range(len(PLAN["seeds"]))], "Every fixed seed")
    group = list(parts.values())
    for i, r in enumerate(group):
        check_hashes(r, FILES)
        require(
            r["seed"] == PLAN["seeds"][i] and r["policy"] == PLAN["policy"] and r["planned"] == N * T,
            "Block",
        )

    def total(k):
        return sum(x[k] for x in group)

    n = len(group) * N
    count = total("failed_histories")
    require(total("planned") == n * T and (total("visited") == n * T or count), "Missing suffix")
    return {
        "sha256_lf": fingerprints(FILES),
        "policy": PLAN["policy"],
        "plan": PLAN,
        "parts": parts,
        "observed_paths": n,
        "failed_paths": count,
        "fraction": count / n,
        "upper_failure_probability": upper(n, count, PLAN["error_probability"]),
        "visited": total("visited"),
        "planned": total("planned"),
        "failures": total("failures"),
        "domain": total("domain"),
        "max_raw": max(x["max_raw"] for x in group),
        "max_settlement": max(x["max_settlement"] for x in group),
        "independent_checks": total("checks"),
        "range_cI": [min(x["range_cI_rel"][0] for x in group), max(x["range_cI_rel"][1] for x in group)],
        "all_new_paths_pass": all(x["finite_gate"] for x in group),
        "stress_pass": domains.verify()["all_constant_sequences_passed"],
        "confidence_in_parameters": False,
        "formal_estimation": False,
        "global": False,
    }


def compute(source, policy, out, workers):
    target = private_directory(out)
    jobs = [(source, policy, target, k) for k in range(len(PLAN["seeds"]))]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        batches = list(pool.map(part, jobs))
    rec = summarize({name: info for name, info, _ in batches})
    results = [x for _, _, rr in batches for x in rr]
    slices = []
    for h in PLAN["ends"]:
        g = [x for x in results if x["stop"] == h]
        q = np.quantile([x["maximum"] for x in g], [0.5, 0.95, 0.99, 1.0])
        require(len(g) == N * len(jobs), "Incomplete prefixes")
        slices.append(
            {
                "h": h,
                "paths": len(g),
                "failed": sum(not x["passed"] for x in g),
                "median": float(q[0]),
                "p95": float(q[1]),
                "p99": float(q[2]),
                "maximum": float(q[3]),
            }
        )
    rec["prefixes"] = slices
    return finish(target, rec, {"路径统计.csv": results, "分期检查.csv": slices})


def verify():
    r = read(audit("horizon"))
    parent = domains.verify()
    require(
        not parent["all_constant_sequences_passed"]
        and parent["parts"]["fresh_cost"]["policy"] == PLAN["policy"],
        "Baseline",
    )
    require(
        {k: v for k, v in r.items() if k not in ["prefixes", "local_sha256"]} == summarize(r["parts"]),
        "Summary",
    )
    v = r["prefixes"]
    require(
        [x["h"] for x in v] == PLAN["ends"]
        and v[-1]["failed"] == r["failed_paths"]
        and v[-1]["maximum"] == r["max_raw"],
        "Terminal",
    )
    for k in ["failed", "median", "p95", "p99", "maximum"]:
        require([x[k] for x in v] == sorted(x[k] for x in v), "Nested")
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("frozen", "policy", "out"):
        cli.add_argument("--" + name, type=Path)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    opts = [args.frozen, args.policy, args.out]
    require(all(opts) or not any(opts), "Provide all paths")
    info = compute(*opts, args.workers) if all(opts) else verify()
    print(
        json.dumps(
            {k: info[k] for k in ("observed_paths", "failed_paths", "upper_failure_probability", "max_raw")}
        )
    )
