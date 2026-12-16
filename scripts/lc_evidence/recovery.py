"""Blind finite-grid recovery at T=35. Covariance loss, not an estimated real-data model."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import finite_score as fs
from .finite_kernels import FILES as KERNEL_FILES
from .finite_kernels import PLAN, grid, load_bank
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

FILES = [*KERNEL_FILES, Path(__file__).resolve(), HERE / "finite_score.py", audit("carry"), audit("cost")]
COUNT = len(PLAN["seeds"]) * PLAN["replications_per_seed"]


def synthetic(bank):
    draws = np.hstack([fs.shock_draws(seed, PLAN["replications_per_seed"]) for seed in PLAN["seeds"]])
    truths = {
        k: fs.observed(fs.raw_load(bank[tuple(point) + (0.0, 0.0)])) for k, point in PLAN["truths"].items()
    }
    return np.hstack([mat @ draws for mat in truths.values()]), truths


def search(bank, Y, method, truths=None):
    # The selected index depends only on Y, the candidate bank and the declared rule.
    # Expected losses computed below use generating covariances solely for diagnostics.
    idx = fs.view(method)
    y = Y[idx]
    values = np.full(Y.shape[1], np.inf)
    winner = np.full(Y.shape[1], -1, dtype=int)
    points = []
    expected = []
    baselines = []
    for name, t in (truths or {}).items():
        ref = t[idx]
        baselines.append((name, ref, 0.5 * float(np.linalg.slogdet(ref @ ref.T)[1]) + 0.5 * len(ref)))
    for rho, sigma in grid():
        raw = fs.raw_load(bank[rho, sigma, 0.0, 0.0])
        loss = {name: np.inf for name, _, _ in baselines}
        for links in fs.method_link(method):
            mat = fs.observed(raw, links)[idx]
            v, w, constant = fs.criterion(mat, y)
            require(np.all(np.isfinite(v)), "Nonfinite loss")
            better = v < values
            winner[better] = len(points)
            values[better] = v[better]
            points.append((rho, sigma, *links))
            for name, t, initial in baselines:
                gap = constant + 0.5 * np.sum((w @ t) ** 2) - initial
                require(gap >= -1.0e-8, "Negative population loss")
                loss[name] = min(loss[name], float(gap))
        for name, z in loss.items():
            expected.append(
                {"method": method, "truth": name, "rho": rho, "sigma": sigma, "expected_excess_loss": z}
            )
    require(min(winner) >= 0, "Unassigned history")
    return np.asarray(points)[winner], values, expected


def scores(fit, truth):
    rho, sigma = truth
    dr = fit[:, 0] - rho
    ds = fit[:, 1] / sigma - 1
    valid = (abs(dr) <= 0.10 + 1.0e-10) & (abs(ds) <= 0.25 + 1.0e-10)
    edge = np.isin(fit[:, 0], [min(PLAN["rho"]), max(PLAN["rho"])]) | np.isin(
        fit[:, 1], [min(PLAN["sigma"]), max(PLAN["sigma"])]
    )
    n = len(fit)
    joint = float(valid.mean())
    return {
        "n": n,
        "bias_rho": float(dr.mean()),
        "rmse_rho": float(np.sqrt(np.mean(dr**2))),
        "mae_rho": float(abs(dr).mean()),
        "mae_sigma_relative": float(abs(ds).mean()),
        "bias_sigma_relative": float(ds.mean()),
        "rmse_sigma_relative": float(np.sqrt(np.mean(ds**2))),
        "on_edge": float(edge.mean()),
        "both_near": joint,
        "mc_se_near": float(np.sqrt(joint * (1 - joint) / n)),
        "sigma_at_min": float((fit[:, 1] == min(PLAN["sigma"])).mean()),
        "rho_at_max": float((fit[:, 0] == max(PLAN["rho"])).mean()),
    }


def near(fit, truth):
    return (
        (abs(fit[:, 0] - truth[0]) <= 0.10 + 1.0e-10) & (abs(fit[:, 1] / truth[1] - 1) <= 0.25 + 1.0e-10)
    ).astype(float)


def summarize(fits):
    by_seed = []
    paired = []
    details = []
    for j, (label, truth) in enumerate(PLAN["truths"].items()):
        piece = {k: x[j * COUNT : (j + 1) * COUNT] for k, x in fits.items()}
        for k, x in piece.items():
            by_seed.append(dict(method=k, truth=label, seed="pooled", **scores(x, truth)))
            for seed, sub in zip(PLAN["seeds"], np.split(x, len(PLAN["seeds"])), strict=True):
                by_seed.append(dict(method=k, truth=label, seed=str(seed), **scores(sub, truth)))
                for i, y in enumerate(sub):
                    details.append(
                        {
                            "method": k,
                            "truth": label,
                            "seed": seed,
                            "rep": i,
                            "rho": y[0],
                            "sigma": y[1],
                            "loading": y[2] if "M" in k else None,
                            "spot_feedback": y[3] if "M" in k else None,
                            "noise": y[4] if "M" in k else None,
                        }
                    )
        for left, right in [
            ("PQB", "PQ"),
            ("PQBM_known", "PQB"),
            ("PQBM_known", "PQM_known"),
            ("PQBM_profile", "PQB"),
            ("PQBM_ignore_price", "PQBM_known"),
            ("PQBM_profile", "PQBM_known"),
        ]:
            d = near(piece[left], truth) - near(piece[right], truth)
            paired.append(
                {
                    "truth": label,
                    "first": left,
                    "second": right,
                    "n": len(d),
                    "gain": float(d.mean()),
                    "mc_se": float(d.std(ddof=1) / np.sqrt(len(d))),
                    "wins": int(sum(d > 0)),
                    "losses": int(sum(d < 0)),
                }
            )
    return by_seed, paired, details


def rounded(digits):
    return {k: round(float(v), 7) if isinstance(v, (float, np.floating)) else v for k, v in digits.items()}


def compute(folder, out):
    directory = private_directory(out)
    bank, info = load_bank(folder)
    local, score, step = fs.profiles(bank)
    Y, truths = synthetic(bank)
    fitted = {}
    gaps = []
    for method in fs.METHODS:
        x, _, e = search(bank, Y, method, truths)
        fitted[method] = x
        gaps += e
        print(method, flush=True)
    table, pairs, records = summarize(fitted)
    minima = []
    for method in fs.METHODS:
        for name, point in PLAN["truths"].items():
            lines = [r for r in gaps if r["truth"] == name and r["method"] == method]
            [best] = sorted(lines, key=lambda r: r["expected_excess_loss"])[:1]
            if name != "between_nodes" and method != "PQBM_ignore_price":
                require(
                    (best["rho"], best["sigma"]) == tuple(point)
                    and abs(best["expected_excess_loss"]) < 1.0e-8,
                    "Generating covariance is not the strict grid minimum",
                )
                require(sum(abs(x["expected_excess_loss"]) < 1.0e-8 for x in lines) == 1, "Grid tie")
            minima.append(rounded(best))
    summary = {
        "sha256_lf": fingerprints(FILES),
        "bank": info,
        "observation_sizes": {k: len(x) for k, x in fs.DATES.items()},
        "unconditional_moments": False,
        "sample_per_truth": COUNT,
        "actual_parameter_estimates": False,
        "inventory_observation_used": False,
        "method": "Quadratic covariance score on 35 observations including the initial sign draw. Exact innovator covariance for independent signs and measurement normals. Linear loadings, not nonlinear simulated histories.",
        "derivatives_relative_check": step,
        "local": [rounded(x) for x in local],
        "recovery": [rounded(x) for x in table if x["seed"] == "pooled"],
        "paired": [rounded(x) for x in pairs],
        "population_minima": minima,
        "interpretation": "Local score linearization is not a confidence interval. Population separation on this grid does not guarantee finite-sample precision. Shared seeds, synthetic measurement scales and known initial state. Date masks are retrospective. Pooled rows combine only the two seeds at a fixed truth.",
        "command": [
            "python -m scripts.lc_evidence.finite_kernels --out BANK",
            "python -m scripts.lc_evidence.recovery --bank BANK --out NEW",
        ],
    }
    return finish(
        directory,
        summary,
        {
            "逐次合成恢复.csv": records,
            "分种子核验.csv": table,
            "配对差异.csv": pairs,
            "总体损失.csv": gaps,
            "局部精度.csv": local,
            "得分矩阵.csv": score,
        },
    )


def verify():
    r = read(audit("recovery"))
    check_hashes(r, FILES)
    require(
        len(r["recovery"]) == len(fs.METHODS) * len(PLAN["truths"]) and r["sample_per_truth"] == COUNT,
        "Full simulation",
    )
    require(
        max(r["derivatives_relative_check"].values()) < 1e-4 and not r["actual_parameter_estimates"],
        "Scope",
    )
    require(
        r["observation_sizes"]["M"] == read(audit("cost"))["adjacent"]["n"]
        and r["observation_sizes"]["B"] == read(audit("carry"))["fixed_methods"]["10th"]["n"],
        "Observation mask",
    )
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bank", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    require((args.bank is None) == (args.out is None), "Specify both paths or none")
    row = compute(args.bank, args.out) if args.bank else verify()
    print(json.dumps({k["method"]: k["both_near"] for k in row["recovery"] if k["truth"] == "default"}))
