"""Prospective synthetic sign separation using a fixed retrospective calendar.

Do not invert actual LC prices. The linear scoring rule is unchanged within a
design. All target signs and all non-target histories use the same R7C policy.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from . import finite_score as fs
from . import recovery
from . import sign_history as sh
from . import sign_maps as rules
from .finite_kernels import load_bank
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

FILES = list(
    dict.fromkeys(
        [
            *sh.FILES,
            audit("sign_history"),
            *recovery.FILES,
            audit("recovery"),
            HERE / "sign_maps.py",
            Path(__file__).resolve(),
        ]
    )
)
SAVED = VERIFY / "lc_evidence_signs_20261216.csv"
T, N, G = sh.T, sh.N, sh.G
DELAYS = sh.PLAN["horizons"]
DESIGNS = sh.PLAN["designs"]
METRICS = rules.METRICS
REF = "PQBM"


def panel(directory, manifest):
    """Read checked nonlinear levels once in calendar-target, group, stratum, arm order."""
    require(
        read(directory / "audit.json") == manifest and manifest["all_dates_passed"],
        "All validation required",
    )
    levels = np.full((4, T, T * N), np.nan)
    innovations = np.empty((fs.SHOCKS, T * N))
    for name, info in manifest["parts"].items():
        folder = directory / name
        require(
            read(folder / "audit.json") == info
            and digest(folder / "failures.json") == info["failures_sha256"],
            "Part",
        )
        records = rows(folder / "history.csv", info["local_sha256"]["history.csv"])
        require(len(records) == info["planned"], "Rows")
        it = iter(records)
        for t in info["times"]:
            for col, (seed, group, other, arm, seq) in enumerate(sh.sequences(t)):
                j = t * N + col
                innovations[:, j] = sh.KERNEL[seq].ravel()
                for h, k in enumerate(seq):
                    r = next(it)
                    require(
                        r["accepted"] == "True"
                        and not r["domain"]
                        and r["kind"] == "date" + str(t)
                        and tuple(int(r[f]) for f in ("seed", "group", "path", "arm", "h", "innovation"))
                        == (seed, group, other, arm, h, k),
                        "Design mismatch",
                    )
                    p, q, f, z = [float(r[key]) for key in ("P", "Q", "F", "state1")]
                    require(min(p, q, f) > 0, "Log domain")
                    levels[:, h, j] = [np.log(p), np.log(q), np.log(f / p), z]
        del records
    require(np.all(np.isfinite(levels)), "Missing levels")
    pre = 0.0
    for t in range(T):
        a = slice(t * N, (t + 1) * N)
        require(np.array_equal(innovations[4 * t : 4 * t + 2, a].T, rules.LABELS), "Labels")
        if t:
            prefix = levels[:, :t, a].reshape(4, t, -1, 4)
            pre = max(pre, float(abs(prefix - prefix[:, :, :, :1]).max()))
    require(pre == 0.0, "Diverging prehistories")
    return levels, innovations


def experiment(raw, levels, innovation):
    """Recompute under both data generators and never train on the test signs."""
    first = raw[:, :, : fs.SHOCKS] @ innovation
    require(abs(first[3] - levels[3]).max() < 1e-12, "Cost process")
    summary = []
    dates = []
    paired = []
    diagnostic = {"joint_quadrature_gap": 0.0, "projection_residual": 0.0, "equivalence_error": 0.0}
    for generator, values in (("R7C", levels), ("linear", first)):
        cells = {}
        for name in DESIGNS:
            ends, y, actual, working = rules.design(name, raw, values)
            for delay in DELAYS:
                blocks = np.empty((T, G, len(METRICS)))
                ties = np.zeros(2, dtype=int)
                for t in range(T):
                    stop = min(t + delay, T - 1)
                    use = ends <= stop
                    result, gap, defect, empty, r = rules.evaluate(
                        y[use, t * N : (t + 1) * N], actual[use, fs.SHOCKS :], working[use], t
                    )
                    diagnostic["joint_quadrature_gap"] = max(diagnostic["joint_quadrature_gap"], gap)
                    diagnostic["projection_residual"] = max(diagnostic["projection_residual"], defect)
                    blocks[t] = result
                    ties += empty
                    dates.append(
                        {
                            "generator": generator,
                            "design": name,
                            "lag_cap": delay,
                            "target": fs.WINDOW[t],
                            "last_model_month": fs.WINDOW[stop],
                            "n": int(use.sum()),
                            "tie_demand": empty[0],
                            "tie_cost": empty[1],
                            "absolute_error_correlation": r,
                            **dict(zip(METRICS, result.mean(axis=0), strict=True)),
                        }
                    )
                cells[name, delay] = blocks
                summary.append(
                    dict(
                        generator=generator,
                        design=name,
                        lag_cap=delay,
                        demand_tie_months=int(ties[0]),
                        cost_tie_months=int(ties[1]),
                        **rules.stats(blocks),
                    )
                )
        for name in DESIGNS:
            for d1, d2 in itertools.pairwise(DELAYS):
                delta = cells[name, d2][:, :, 3:] - cells[name, d1][:, :, 3:]
                require(delta.min() > -5e-12, "Oracle lost information over time")
        for delay in DELAYS:
            for left, right in [(REF, "unit_M"), ("noisy_M", "smaller_link")]:
                err = float(abs(cells[left, delay] - cells[right, delay]).max())
                require(err < 1e-10, "Invertible measurement transformation")
                diagnostic["equivalence_error"] = max(diagnostic["equivalence_error"], err)
            for lhs, rhs in [
                ("PQ", "P"),
                ("PQB", "PQ"),
                ("PQM", "PQ"),
                (REF, "PQB"),
                (REF, "PQM"),
                *[(k, REF) for k in DESIGNS[5:]],
            ]:
                delta = cells[lhs, delay] - cells[rhs, delay]
                if lhs not in {"noisy_M", "smaller_link"}:
                    require(
                        delta[:, :, 3:].min() > -5e-12, "Oracle lost information with more observations"
                    )
                paired.append(
                    dict(generator=generator, lag_cap=delay, left=lhs, right=rhs, **rules.stats(delta))
                )
        if generator == "R7C":
            primary = cells
        else:
            for key, linear_blocks in cells.items():
                paired.append(
                    dict(
                        generator="R7C_minus_linear",
                        lag_cap=key[1],
                        left=key[0],
                        right=key[0],
                        **rules.stats(primary[key] - linear_blocks),
                    )
                )
    return summary, dates, paired, diagnostic


def compute(history, bank_folder, out):
    target = private_directory(out)
    ref = sh.verify()
    levels, innovation = panel(history, ref)
    bank, meta = load_bank(bank_folder)
    require(meta == recovery.verify()["bank"], "Working linear bank")
    raw = fs.raw_load(bank[fs.BASE])
    metrics, dates, paired, checks = experiment(raw, levels, innovation)
    info = {
        "sha256_lf": fingerprints(FILES),
        "policy": sh.PLAN["policy"],
        "seed": sh.SEED,
        "paths": T * N,
        "states": ref["visited"],
        "all_dates_passed": ref["all_dates_passed"],
        "unit": "months",
        "month_masks": {k: len(v) for k, v in fs.DATES.items()},
        "strategies": len(DESIGNS),
        "evaluations": len(metrics),
        "diagnostics": checks,
        "primary": [r for r in metrics if r["generator"] == "R7C"],
        "paired": [r for r in paired if r["generator"] == "R7C" and r["lag_cap"] == T - 1],
        "scope": "Synthetic R7C cases only. Perfectly known working parameters except explicit mapping error. The upper benchmark is conditional on all other signs, the assumed observation law and the sampled histories. It is not attainable from a real panel. Means are calendar-balanced. The longest lag uses all available historical model dates. No release-time claim.",
        "method": "Linear projection trained on no trajectories, nominal Gaussian measurement noise integrated conditional on R7C paths. Univariate probabilities by normal CDF, joint probabilities by deterministic integration, marginal oracle by whitening each pair. Ties split evenly and independently. SE over independent blocks with all four arms and all four strata, propagated over independent target dates.",
        "no_actual_innovations_recovered": True,
        "real_estimation": False,
        "references": [
            "https://www.mit.edu/~6.450/handouts/6.450book.pdf#page=269",
            "https://doi.org/10.1093/biomet/41.3-4.351",
            "https://math.wsu.edu/emeriti/wsu-profile/alangenz/",
        ],
    }
    return finish(
        target, info, {"方向识别.csv": metrics, "分月份与可见范围.csv": dates, "成对改进.csv": paired}
    )


def verify():
    r = read(audit("signs"))
    check_hashes(r, FILES)
    parent = sh.verify()
    require(
        parent["all_dates_passed"]
        and parent["policy"] == r["policy"]
        and parent["visited"] == r["states"]
        and r["paths"] == T * N
        and r["seed"] == sh.SEED,
        "Source",
    )
    require(digest(SAVED, True) == r["local_sha256"]["方向识别.csv"], "Synthetic results file")
    data = rows(SAVED)
    ix = {(z["generator"], z["design"], int(z["lag_cap"])): z for z in data}
    require(len(data) == len(ix) == 2 * len(DESIGNS) * len(DELAYS) == r["evaluations"], "Panel count")
    require(len(r["primary"]) == len(data) // 2 and len(r["paired"]) == len(DESIGNS), "Panel scope")
    for k in ("linear", "R7C"):
        for name in DESIGNS:
            for lag in DELAYS:
                a = ix[k, name, lag]
                for v in ("cost", "demand"):
                    require(0 <= float(a[v]) <= float(a["oracle_" + v]) + 1e-12 <= 1 + 1e-12, "Marginal")
                require(
                    0 <= float(a["joint"]) <= min(float(a[v]) for v in ("cost", "demand")) + 1e-12, "Joint"
                )
    for v in r["primary"]:
        original = ix["R7C", v["design"], v["lag_cap"]]
        require(all(str(x) == original[k] for k, x in v.items()), "Primary mismatch")
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("history", "bank", "out"):
        cli.add_argument("--" + k, type=Path)
    a = cli.parse_args()
    paths = [a.history, a.bank, a.out]
    require(all(paths) or not any(paths), "Incomplete paths")
    rec = compute(*paths) if all(paths) else verify()
    print(
        json.dumps({r["design"]: [r[k] for k in METRICS] for r in rec["primary"] if r["lag_cap"] == T - 1})
    )
