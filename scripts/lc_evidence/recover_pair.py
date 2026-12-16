"""Matched-sign recovery under nonlinear histories and the finite linear benchmark.

Uses the very same noise draws in each pair. Refits no actual observations and
does not claim to have optimized the nonlinear structural likelihood.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from model.dsge.parameters import Parameters

from . import domains, recovery, sample
from . import finite_score as fs
from .finite_kernels import load_bank
from .record import (
    audit,
    check_hashes,
    fingerprints,
    finish,
    private_directory,
    read,
    require,
    rows,
)

FILES = list(
    dict.fromkeys(
        [*recovery.FILES, *domains.FILES, audit("domains"), audit("recovery"), Path(__file__).resolve()]
    )
)
TRUTH = fs.PLAN["truths"]["default"]
N = sample.PLAN["iid"]["count_per_seed"]
SAMPLES = ("iid", "fresh_iid")
KERNEL = np.asarray(list(itertools.product([-1.0, 1.0], repeat=4)))


def measure(logp, logq, logbasis, zm):
    m = fs.LINK[0] * zm + fs.LINK[1] * logp
    return np.vstack(
        [fs.DATES[k] @ series for k, series in zip(fs.LABELS, [logp, logq, logbasis, m], strict=True)]
    )


def matrices(table, key, A):
    signs = list(domains.draws(key, KERNEL, Parameters().shock_names))
    n = len(signs)
    require(n == 2 * N and len(table) == n * fs.T, "All histories")

    def field(name):
        return np.array([float(r[name]) for r in table]).reshape(n, fs.T).T

    for i, (seed, g, j, arm, codes) in enumerate(signs):
        for h, k in enumerate(codes):
            r = table[fs.T * i + h]
            require(
                (int(r["seed"]), int(r["group"]), int(r["path"]), int(r["h"]), int(r["innovation"]))
                == (seed, g, j, h, int(k))
                and int(r["arm"]) == arm == 0
                and not r["domain"],
                "History order",
            )
    coded = np.array([seq[-1] for seq in signs])
    innovations = KERNEL[coded].reshape(n, -1).T
    p = field("P")
    f = field("F")
    q = field("Q")
    require(min(p.min(), f.min(), q.min()) > 0, "Log domain")
    pm = np.log(p)
    qm = np.log(q)
    b = np.log(f / p)
    # Both levels are differenced. No arbitrary initial scaling remains.
    zm = field("state1")
    truth = measure(pm, qm, b, zm)
    linear = A[:, : fs.SHOCKS] @ innovations
    cfg = sample.PLAN["iid"]["errors_seeds"] if key == "iid" else domains.PLAN["holdout"]["errors"]
    noise = np.hstack([np.random.default_rng(seed).standard_normal((fs.SHOCKS, N)) for seed in cfg])
    additive = A[:, fs.SHOCKS :] @ noise
    # Recreate the observation errors before differencing, including the shared spot error.
    ep, eq, eb, em = np.split(noise, 4)
    check = measure(
        pm + ep * fs.PLAN["errors"]["P"],
        qm + eq * fs.PLAN["errors"]["Q"],
        b + eb * fs.PLAN["errors"]["B"],
        zm,
    )
    check[fs.SLICES["M"]] += fs.LINK[2] * fs.DATES["M"] @ em
    require(np.max(abs(check - (truth + additive))) < 1e-13, "Level noise or timing")
    ref = np.zeros_like(zm)
    for h in range(fs.T):
        ref[h] = TRUTH[1] * innovations[4 * h + 1] + (TRUTH[0] * ref[h - 1] if h else 0.0)
    require(np.max(abs(zm - ref)) < 1e-13, "Cost state")
    info = []
    for label, idx in fs.SLICES.items():
        gap = truth[idx] - linear[idx]
        rms = float(np.sqrt(np.mean(gap**2)))
        info.append(
            {
                "sample": key,
                "channel": label,
                "observations_per_path": len(gap),
                "difference_rms": rms,
                "maximum_gap": float(abs(gap).max()),
                "relative_to_signal": rms / float(np.sqrt(np.mean(truth[idx] ** 2))),
                "relative_to_noise": rms / float(np.sqrt(np.mean(additive[idx] ** 2))),
            }
        )
    return linear + additive, truth + additive, info


def comparisons(old, new):
    diff = recovery.near(new, TRUTH) - recovery.near(old, TRUTH)
    return {
        "n": len(old),
        "joint_difference": float(np.mean(diff)),
        "paired_se": float(diff.std(ddof=1) / np.sqrt(len(diff))),
        "entered": int((diff == 1).sum()),
        "exited": int((diff == -1).sum()),
        "same_parameters": int(np.all(old[:, :2] == new[:, :2], axis=1).sum()),
        "mean_change_in_rho": float(np.mean(new[:, 0] - old[:, 0])),
        "mean_change_in_scale": float(np.mean(new[:, 1] - old[:, 1])),
    }


def compute(folder, bank_folder, out):
    directory = private_directory(out)
    parent = domains.verify()
    require(parent == read(folder / "audit.json"), "Wrong sample")
    bank, meta = load_bank(bank_folder)
    require(meta == recovery.verify()["bank"], "Wrong bank")
    A = fs.observed(fs.raw_load(bank[fs.BASE]))
    y = []
    differences = []
    for tag in SAMPLES:
        known = parent["parts"][tag]
        table = rows(folder / tag / "history.csv", known["local_sha256"]["history.csv"])
        lin, nl, stats = matrices(table, tag, A)
        y.extend([lin, nl])
        differences += stats
    scores = []
    paired = []
    details = []
    all_y = np.hstack(y)
    for method in fs.METHODS:
        values, _, _ = recovery.search(bank, all_y, method)
        fit = np.split(values, 4)
        for j, tag in enumerate(SAMPLES):
            first, second = fit[2 * j : 2 * j + 2]
            paired.append(dict(sample=tag, method=method, **comparisons(first, second)))
            for design, k in (("linear", first), ("nonlinear", second)):
                scores.append(
                    dict(sample=tag, method=method, generator=design, **recovery.scores(k, TRUTH))
                )
                for i, row in enumerate(k):
                    details.append(
                        {
                            "sample": tag,
                            "group": i // N,
                            "path": i % N,
                            "generator": design,
                            "method": method,
                            "rho": row[0],
                            "sigma": row[1],
                            "loading": row[2] if "M" in method else None,
                            "feedback": row[3] if "M" in method else None,
                            "noise": row[4] if "M" in method else None,
                        }
                    )
    report = {
        "sha256_lf": fingerprints(FILES),
        "T": fs.T,
        "histories_per_batch": 2 * N,
        "masks": {k: len(v) for k, v in fs.DATES.items()},
        "policy": parent["parts"]["fresh_iid"]["policy"],
        "truth": TRUTH,
        "samples_eligible": {tag: parent["parts"][tag]["finite_gate"] for tag in SAMPLES},
        "noise_seeds": [sample.PLAN["iid"]["errors_seeds"], domains.PLAN["holdout"]["errors"]],
        "signals": differences,
        "paired": paired,
        "statistics": scores,
        "uses_real_observations": False,
        "nonlinear_likelihood_optimized": False,
        "scope": "Compare the same finite linear covariance criterion on first-order and R7C-generated data. The target shock is always a sign with the default synthetic scale. All other economic parameters and initial state fixed. Unknown proxy link only in the profiled case. Prefixes and incomplete paths cannot be pooled.",
    }
    return finish(
        directory,
        report,
        {
            "逐对恢复结果.csv": details,
            "信号差异.csv": differences,
            "逐方法误差.csv": scores,
            "配对检验.csv": paired,
        },
    )


def verify():
    r = read(audit("recover_pair"))
    check_hashes(r, FILES)
    require(r["T"] == fs.T and r["truth"] == TRUTH and r["histories_per_batch"] == 2 * N, "Design")
    require(
        len(r["statistics"]) == 4 * len(fs.METHODS) and len(r["paired"]) == 2 * len(fs.METHODS),
        "Missing comparisons",
    )
    for a in r["paired"]:
        require(abs(a["joint_difference"] - (a["entered"] - a["exited"]) / a["n"]) < 1.0e-14, "Pair counts")
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("histories", "bank", "out"):
        cli.add_argument("--" + name, type=Path)
    a = cli.parse_args()
    paths = [a.histories, a.bank, a.out]
    require(all(paths) or not any(paths), "Paths required")
    info = compute(*paths) if all(paths) else verify()
    print(
        json.dumps(
            {
                z["method"]: z["both_near"]
                for z in info["statistics"]
                if z["sample"] == "fresh_iid" and z["generator"] == "nonlinear"
            }
        )
    )
