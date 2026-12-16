"""Keep the failed synthetic histories and audit their residuals, continuations and conditioning."""

import argparse
import itertools
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import collocate, domains, sample
from . import euler_precision as hi
from .disk import frozen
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
    rows,
    write_json,
)

SPEC = HERE / "boundary_scope.json"
PLAN = read(SPEC)
FILES = list(
    dict.fromkeys(
        [*domains.FILES, HERE / "euler_precision.py", audit("domains"), SPEC, Path(__file__).resolve()]
    )
)
T = PLAN["months"]
N = PLAN["draws"]
BLOCKS = {"Z": slice(0, 4), "K": slice(4, 11), "B": slice(11, 17)}
MASKS = ["".join(t) or "-" for n in range(4) for t in itertools.combinations(BLOCKS, n)]
TARGETS = {tuple(v) for v in PLAN["decimal_points"]}


def mix(base, x, mask):
    require(mask in MASKS and len(base) == len(x) == 17, "State partition")
    y = base.copy()
    if mask != "-":
        for b in mask:
            y[BLOCKS[b]] = x[BLOCKS[b]]
    return y


def sources(src):
    expected = domains.verify()
    q = expected["parts"]["corners"]
    d = src / "corners"
    require(
        read(src / "audit.json") == expected
        and read(d / "audit.json") == q
        and q["policy"] == PLAN["policy"]
        and digest(d / "failures.json") == q["failures_sha256"],
        "Histories",
    )
    history = rows(d / "history.csv", q["local_sha256"]["history.csv"])
    bad = read(d / "failures.json")

    def key(v):
        return (int(v["innovation"]), int(v["h"]))

    data = {key(v): v for v in history}
    errors = {key(v): v["raw"] for v in bad}
    require(
        sorted(data) == list(itertools.product(range(N), range(T)))
        and len(data) == len(history) == q["visited"]
        and len(bad) == len(errors) == q["failures"],
        "Keys",
    )
    return data, errors


def outside(raw):
    return {k: float(y) for k, y in raw["residuals"].items() if abs(y) > PLAN["tolerance"]}


def record(row):
    return {
        k: row[k]
        for k in (
            "accepted",
            "domain",
            "settlement",
            "raw_max",
            "worst",
            "independent",
            *sample.MARGINS,
            "cI_rel",
            "cF_rel",
            "I",
            "P",
            "F",
            "Q",
            "C",
            "K_e",
        )
    }


def equal(a, b):
    require(
        a["accepted"] == (b["accepted"] == "True")
        and a["domain"] == b["domain"]
        and a["worst"] == b["worst"],
        "Classification",
    )
    for k in ("settlement", "raw_max", "P", "F", "Q", "C", "K_e", "cI_rel", "cF_rel"):
        require(abs(a[k] - float(b[k])) < 1e-13, "Reproduction " + k)


def observe(m, s, full):
    # The original evaluator intentionally returns no diagnostic values for
    # invalid inputs. Do not assign an artificial zero residual to such states.
    try:
        return sample.observe(m, s, full)
    except KeyError as exc:
        if exc.args != ("diagnostics",):
            raise
        c, raw, err = frozen.at_point(m, s)
        require(
            raw["domain_errors"]
            and not raw["passed"]
            and raw["max_abs_residual"] is None
            and not raw["residuals"]
            and "diagnostics" not in raw,
            "Expected explicit economic-domain rejection",
        )
        r = {
            "accepted": False,
            "domain": "|".join(raw["domain_errors"]),
            "settlement": err,
            "raw_max": None,
            "worst": "domain",
            "independent": None,
            **{k: None for k in sample.MARGINS},
            "cI_rel": c.consumption[1] / m.c0.consumption[1] - 1,
            "cF_rel": c.consumption[3] / m.c0.consumption[3] - 1,
            "I": c.inventory,
            "P": c.spot,
            "F": c.forward,
            "Q": c.q,
            "C": c.commitment,
            "K_e": None,
        }
        r["J"] = c.investment
        return c, r, raw


def audit_state(m, x, ident, full, bad, path):
    s = m.unpack_state(x)
    c, r, raw = observe(m, s, full)
    if not r["accepted"]:
        bad.append(
            {
                **ident,
                "innovations": path,
                "state": s.as_dict(),
                "decision": c.as_dict(),
                "domain": raw["domain_errors"],
                "settlement": float(r["settlement"]),
                "raw": outside(raw),
                "minima": {k: r[k] for k in sample.MARGINS},
                "worst": r["worst"],
            }
        )
    return s, c, r, raw


def worker(args):
    source, policy, start, data, errors = args
    m, info = collocate.load(source, policy)
    require(
        info == domains.verify()["policy"]
        and digest(policy / "policy.json") == PLAN["policy"]
        and m.ns == 17
        and m.p.shock_names == ("z_omega", "z_m", "z_pj", "z_kappa")
        and np.array_equal(m.eps, list(itertools.product([-1, 1], repeat=4)))
        and np.all(m.prob == 1 / N)
        and sample.PLAN["tolerance"] == PLAN["tolerance"] == frozen.TOL
        and PLAN["settlement"] == sample.PLAN["settlement"],
        "Frozen R7C",
    )
    parts = {k: [] for k in ["original", "excess", "euler", "decimal", "successors", "hybrids", "failures"]}
    checker = None
    for j in range(start, start + 4):
        code = m.eps[j].astype(int).tolist()
        ever = False
        prior = m.base.copy()
        prior[:4] = m.eps[j] * m.p.shock_scales
        for h in range(T):
            old = data[j, h]
            x = np.array([float(old[f"state{i}"]) for i in range(m.ns)])
            require(np.max(np.abs(x - prior)) <= 1e-13, "State transition")
            loc = {"j": j, "h": h}
            s, c, r, raw = audit_state(
                m,
                x,
                {"experiment": "original", **loc},
                (j * T + h) % 211 == 0,
                parts["failures"],
                [code] * (h + 1),
            )
            equal(r, old)
            require(not r["domain"] and r["accepted"] == ((j, h) not in errors), "Residual flags")
            matches = outside(raw)
            reference = errors.get((j, h), {})
            require(matches.keys() == reference.keys(), "Missing original residual")
            for name, v in matches.items():
                require(abs(v - reference[name]) < 1e-13, "Changed residual")
                parts["excess"].append({**loc, "condition": name, "value": v, "worst": name == r["worst"]})
            ever = ever or not r["accepted"]
            parts["original"].append({**loc, "ever_failed": ever, **record(r)})
            xp = np.stack([m.pack_state(frozen.next_state(s, c, eps, m.p)) for eps in m.eps])
            prior = xp[j]
            future = m.controls(None, xp)
            decimals = hi.diagnostics(c, future, m.p, raw["residuals"], PLAN["decimal_digits"])
            parts["euler"].extend({**loc, **item} for item in decimals)
            if (j, h) in TARGETS:
                if checker is None:
                    checker = hi.PriceConsumption(m, PLAN["decimal_digits"])
                deep = checker.check(x, xp, c, future, raw["residuals"])
                parts["decimal"].extend({**loc, **item} for item in deep)
            if h + 1 in PLAN["lengths"]:
                k = h + 1
                for t, y in enumerate(xp):
                    case = {"experiment": "successor", "j": j, "k": k, "new": t}
                    _, _, v, _ = audit_state(
                        m, y, case, t == j, parts["failures"], [code] * k + [m.eps[t].astype(int).tolist()]
                    )
                    if t == j:
                        equal(v, data[j, k])
                    parts["successors"].append(
                        {
                            **case,
                            "prior_failed": ever,
                            "ever_failed": ever or not v["accepted"],
                            **record(v),
                        }
                    )
            if h in PLAN["hybrid_h"]:
                for mask in MASKS:
                    case = {"experiment": "hybrid", **loc, "mask": mask}
                    y = mix(m.base, x, mask)
                    _, _, v, _ = audit_state(m, y, case, mask == "ZKB", parts["failures"], None)
                    if mask == "ZKB":
                        equal(v, old)
                    parts["hybrids"].append({**case, **record(v)})
        print("replayed", j, "constant signs plus continuations", flush=True)
    return parts


def tally(a):
    known = [v for v in a if not v["domain"]]
    worst = max(known, key=lambda v: v["raw_max"], default=None)
    return {
        "n": len(a),
        "domain_by_distinct_row": dict(
            Counter(
                label
                for v in a
                if v["domain"]
                for label in sorted(
                    {e.split(": ", 1)[-1] if e.startswith("branch ") else e for e in v["domain"].split("|")}
                )
            )
        ),
        "failed": sum(not v["accepted"] for v in a),
        "domain": sum(bool(v["domain"]) for v in a),
        "max_raw": float(worst["raw_max"]) if worst else None,
        "worst": worst["worst"] if worst else None,
        "max_settlement": float(max(v["settlement"] for v in known)) if known else None,
        "scalar_checks": sum(v["independent"] is not None for v in known),
        "min_cI_rel": float(min(v["cI_rel"] for v in known)) if known else None,
    }


def subsequent(a):
    b = tally(a)
    prior = sum(bool(v["prior_failed"]) for v in a)
    hits = sum(not v["prior_failed"] and not v["accepted"] for v in a)
    remained = sum(bool(v["prior_failed"]) and not v["accepted"] for v in a)
    ever = sum(bool(v["ever_failed"]) for v in a)
    require(
        all(v["ever_failed"] == (v["prior_failed"] or not v["accepted"]) for v in a)
        and hits + remained == b["failed"]
        and ever == prior + hits,
        "Lost failures",
    )
    return {
        **b,
        "prior_pass": len(a) - prior,
        "first_hits": hits,
        "prior_failed": prior,
        "still_failed": remained,
        "passes_after_failure": prior - remained,
        "ever_failed": ever,
    }


def condition_counts(table):
    buckets = {}
    for r in table:
        name = r["condition"]
        block = name.split(".")[0]
        buckets.setdefault(block, set()).add((r["j"], r["h"]))
    return {
        "entries": len(table),
        "by_label": dict(Counter(v["condition"] for v in table)),
        "by_block_distinct_states": {k: len(v) for k, v in sorted(buckets.items())},
        "by_largest_absolute_residual": dict(Counter(v["condition"] for v in table if v["worst"])),
    }


def summarize(p):
    ref = domains.verify()["parts"]["corners"]
    histories = []
    for j, eps in enumerate(itertools.product([-1, 1], repeat=4)):
        block = [v for v in p["original"] if v["j"] == j]
        bad = [v for v in block if not v["accepted"]]
        histories.append(
            {
                "j": j,
                "signs": list(eps),
                "first_h": bad[0]["h"] if bad else None,
                **tally(block),
                "ever_failed_dates": sum(v["ever_failed"] for v in block),
            }
        )
    detail = [
        {"k": k, "j": j, **subsequent([r for r in p["successors"] if r["k"] == k and r["j"] == j])}
        for k in PLAN["lengths"]
        for j in range(N)
    ]
    releases = [
        {"k": k, **subsequent([r for r in p["successors"] if r["k"] == k])} for k in PLAN["lengths"]
    ]
    cases = [
        {"h": h, "mask": mask, **tally([r for r in p["hybrids"] if r["mask"] == mask and r["h"] == h])}
        for h in PLAN["hybrid_h"]
        for mask in MASKS
    ]
    mixtures = [{"mask": mask, **tally([r for r in p["hybrids"] if r["mask"] == mask])} for mask in MASKS]
    agg = p["euler"]
    best = max(agg, key=lambda v: abs(v["gap"]))
    deep = p["decimal"]
    info = {
        "sha256_lf": fingerprints(FILES),
        "policy": PLAN["policy"],
        "plan": PLAN,
        "parent_history": ref["local_sha256"]["history.csv"],
        "parent_failures": ref["failures_sha256"],
        "kernel": ["z_omega", "z_m", "z_pj", "z_kappa"],
        "original": tally(p["original"]),
        "histories": histories,
        "excess": condition_counts(p["excess"]),
        "continuations": tally(p["successors"]),
        "by_length": releases,
        "diagnostic_states": tally(p["hybrids"]),
        "by_subset": mixtures,
        "subsets": {
            "Z": "four exogenous states",
            "K": "real pipeline, output and commitments",
            "B": "bonds, futures exposures and inherited forward",
            "-": "deterministic pre-shock anchor",
        },
        "failure_rows": len(p["failures"]),
        "euler": {
            "count": len(agg),
            "max_aggregation_diff": float(max(v["diff"] for v in agg)),
            "largest_gap": best,
            "coefficient_checks": len(deep),
            "deep_max_diff": float(max(v["difference"] for v in deep)),
            "deep_max_price_consumption_diff": float(
                max(v["maximum_price_or_consumption_difference"] for v in deep)
            ),
            "deep_flag_differences": sum(
                (abs(v["binary"]) > PLAN["tolerance"]) != (abs(v["precise"]) > PLAN["tolerance"])
                for v in deep
            ),
            "recomputed": [
                max((v for v in deep if [v["j"], v["h"]] == z), key=lambda v: abs(v["binary"]))
                for z in PLAN["decimal_points"]
            ],
        },
        "counterfactual_policies": False,
        "formal_estimation": False,
        "global": False,
        "valid_after_prior_failure": False,
        "interpretation": "Failures of this numerical policy at fixed synthetic inputs. Immediate continuation includes failed prefixes and does not restore a certified equilibrium history. Residual labels overlap. Hybrid states are separate conditioning diagnostics without probabilities or causal interpretation.",
    }
    check(info)
    return info, {
        "prefix_detail.csv": detail,
        "hybrid_summary.csv": cases,
        "continuation_summary.csv": releases,
    }


def check(rec):
    check_hashes(rec, FILES)
    q = domains.verify()["parts"]["corners"]
    require(
        rec["policy"] == PLAN["policy"] == q["policy"]
        and rec["plan"] == PLAN
        and rec["parent_history"] == q["local_sha256"]["history.csv"]
        and rec["parent_failures"] == q["failures_sha256"],
        "Lineage",
    )
    base = rec["original"]
    counts = rec["excess"]
    require(
        base["n"] == q["visited"] == N * T
        and base["failed"] == q["failures"]
        and base["domain"] == q["domain"] == 0
        and counts["by_largest_absolute_residual"] == q["by_worst"]
        and counts["entries"] == sum(counts["by_label"].values())
        and all(0 < k <= base["failed"] for k in counts["by_block_distinct_states"].values()),
        "Overlapping violations",
    )
    close(base["max_raw"], q["max_raw"], 1e-13)
    histories = rec["histories"]
    require(
        [v["j"] for v in histories] == list(range(N))
        and all(v["n"] == T for v in histories)
        and sum(v["failed"] for v in histories) == base["failed"]
        and sum(v["first_h"] is not None for v in histories) == q["failed_histories"]
        and min(v["first_h"] for v in histories if v["failed"]) == q["earliest_h"],
        "Signs",
    )
    after = rec["by_length"]
    require(
        [v["k"] for v in after] == PLAN["lengths"]
        and all(
            v["n"] == N * N == v["prior_pass"] + v["prior_failed"]
            and v["failed"] == v["first_hits"] + v["still_failed"]
            and v["prior_failed"] == v["still_failed"] + v["passes_after_failure"]
            and v["ever_failed"] == v["prior_failed"] + v["first_hits"]
            and v["prior_failed"]
            == N * sum(h["first_h"] is not None and h["first_h"] < v["k"] for h in histories)
            for v in after
        ),
        "Conditioning",
    )
    sub = rec["by_subset"]
    require(
        [v["mask"] for v in sub] == MASKS and all(v["n"] == N * len(PLAN["hybrid_h"]) for v in sub),
        "Hybrid count",
    )
    for key, stat in [("continuations", after), ("diagnostic_states", sub)]:
        require(
            all(rec[key][a] == sum(v[a] for v in stat) for a in ("n", "failed", "domain", "scalar_checks")),
            "Complete check",
        )
    require(
        rec["failure_rows"]
        == sum(rec[k]["failed"] for k in ("original", "continuations", "diagnostic_states")),
        "All failures",
    )
    u = rec["euler"]
    require(
        u["count"] == 4 * T * N
        and u["coefficient_checks"] == 4 * len(TARGETS)
        and u["max_aggregation_diff"] < 2e-14
        and u["deep_max_diff"] < 2e-12
        and u["deep_flag_differences"] == 0
        and [[r["j"], r["h"]] for r in u["recomputed"]] == PLAN["decimal_points"]
        and all(abs(r["precise"]) > PLAN["tolerance"] for r in u["recomputed"]),
        "Decimal",
    )
    close(abs(u["largest_gap"]["gap"]), base["max_raw"], 1e-13)
    require(
        not any(
            rec[k]
            for k in ["global", "formal_estimation", "counterfactual_policies", "valid_after_prior_failure"]
        ),
        "Scope",
    )


def compute(source, policy, histories, out, workers):
    require(workers > 0, "Positive worker count")
    data, errors = sources(histories)
    dest = private_directory(out)
    jobs = [
        (source, policy, i, {k: v for k, v in data.items() if i <= k[0] < i + 4}, errors)
        for i in range(0, N, 4)
    ]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        blocks = list(pool.map(worker, jobs))
    merged = {k: [row for part in blocks for row in part[k]] for k in blocks[0]}
    result, aux = summarize(merged)
    write_json(dest / "failures.json", merged.pop("failures"))
    result["failures_sha256"] = digest(dest / "failures.json")
    return finish(dest, result, {**{k + ".csv": v for k, v in merged.items()}, **aux})


def verify():
    r = read(audit("boundary"))
    check(r)
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("frozen", "policy", "histories", "out"):
        cli.add_argument("--" + key, type=Path)
    cli.add_argument("--workers", type=int, default=1)
    ns = cli.parse_args()
    opts = (ns.frozen, ns.policy, ns.histories, ns.out)
    require(all(opts) or not any(opts), "Provide all private inputs and a new destination")
    r = compute(*opts, ns.workers) if all(opts) else verify()
    print(json.dumps({k: r[k] for k in ("original", "continuations", "diagnostic_states", "excess")}))
