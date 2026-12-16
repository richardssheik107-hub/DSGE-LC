"""Sensitivity of finite synthetic recovery to noise, restrictions and quadratic loss."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import finite_score as fs
from . import recovery as base
from . import separation as sep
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
from .separation import DESIGN

FILES = [*base.FILES, audit("recovery"), sep.SPEC, HERE / "separation.py", Path(__file__).resolve()]
N = DESIGN["per_seed"] * len(DESIGN["seeds"])
CANDIDATES = np.array(grid())


def moments(bank, draws, link):
    return np.hstack(
        [
            fs.observed(fs.raw_load(bank[tuple(v) + (0.0, 0.0)]), link) @ draws
            for v in PLAN["truths"].values()
        ]
    )


def match(bank, y, link, panel):
    idx = fs.view(panel)
    v = sep.directions(panel)
    target = np.cos(v @ y[idx])
    g = []
    c = []
    for rho, sig in CANDIDATES:
        A = fs.observed(fs.raw_load(bank[rho, sig, 0.0, 0.0]), link)[idx]
        loss, _, _ = fs.criterion(A, y[idx])
        expectation = sep.characteristic(v, A, fs.SHOCKS)
        g.append(loss)
        c.append(sep.characteristic_loss(expectation, target))
    require(np.all(np.isfinite(g)) and np.all(np.isfinite(c)), "Invalid objective")
    return np.asarray(g), np.asarray(c)


def fit_restricted(g, truth):
    masks = {"cov": np.ones(len(CANDIDATES), bool)}
    if tuple(truth) in grid():
        masks.update(rho_given=CANDIDATES[:, 0] == truth[0], sigma_given=CANDIDATES[:, 1] == truth[1])
    return {key: CANDIDATES[k][g[k].argmin(axis=0)] for key, k in masks.items()}


def profile(bank, Y):
    opts = fs.method_link("PQBM_profile")
    ref = np.array(fs.LINK)
    modes = {"estimate_lambda": 0, "estimate_g": 1, "estimate_noise": 2, "profile_all": None}
    fit = {name: np.full((Y.shape[1], 5), np.nan) for name in modes}
    loss = {name: np.full(Y.shape[1], np.inf) for name in modes}
    for rho, sig in CANDIDATES:
        raw = fs.raw_load(bank[rho, sig, 0.0, 0.0])
        for link in opts:
            dist, _, _ = fs.criterion(fs.observed(raw, link), Y)
            for name, i in modes.items():
                if i is not None and np.any((np.arange(3) != i) & (np.asarray(link) != ref)):
                    continue
                k = dist < loss[name]
                fit[name][k] = [rho, sig, *link]
                loss[name][k] = dist[k]
    require(all(np.isfinite(x).all() for x in fit.values()), "Unfitted histories")
    return fit


def fits(bank):
    draws = np.hstack([fs.shock_draws(seed, DESIGN["per_seed"]) for seed in DESIGN["seeds"]])
    all_fits = {key: {} for key in PLAN["truths"]}
    for case, sd in DESIGN["measurements"].items():
        link = (*fs.LINK[:2], sd)
        Y = moments(bank, draws, link)
        g, c = match(bank, Y, link, "PQBM")
        cov0, cos0 = match(bank, Y, link, "PQB") if case == "reference" else (None, None)
        estimated = profile(bank, Y) if case == "reference" else {}
        for j, (name, v) in enumerate(PLAN["truths"].items()):
            sl = slice(N * j, N * (j + 1))
            d = all_fits[name]
            a = fit_restricted(g[:, sl], v)
            a["cos"] = CANDIDATES[c[:, sl].argmin(axis=0)]
            d.update({case + "_" + key: x for key, x in a.items()})
            if case == "reference":
                d["no_M_cov"] = CANDIDATES[cov0[:, sl].argmin(axis=0)]
                d["no_M_cos"] = CANDIDATES[cos0[:, sl].argmin(axis=0)]
                d.update({k: x[sl] for k, x in estimated.items()})
        print(case, flush=True)
    return all_fits


def summarize(all_fits):
    main = []
    details = []
    paired = []
    for name, methods in all_fits.items():
        truth = PLAN["truths"][name]
        for key, x in methods.items():
            score = base.scores(x, truth)
            main.append(dict(truth=name, method=key, seed="pooled", **score))
            for seed, chunk in zip(DESIGN["seeds"], np.split(x, len(DESIGN["seeds"])), strict=True):
                main.append(dict(truth=name, method=key, seed=str(seed), **base.scores(chunk, truth)))
                for j, u in enumerate(chunk):
                    details.append(
                        {
                            "truth": name,
                            "method": key,
                            "seed": seed,
                            "rep": j,
                            "rho": u[0],
                            "sigma": u[1],
                            "estimated_lambda": u[2]
                            if len(u) > 2 and key in {"estimate_lambda", "profile_all"}
                            else None,
                            "estimated_g": u[3]
                            if len(u) > 2 and key in {"estimate_g", "profile_all"}
                            else None,
                            "estimated_noise": u[4]
                            if len(u) > 2 and key in {"estimate_noise", "profile_all"}
                            else None,
                        }
                    )
            second = "reference_cos" if key.endswith("_cos") else "reference_cov"
            if key != second:
                d = base.near(x, truth) - base.near(methods[second], truth)
                paired.append(
                    {
                        "truth": name,
                        "first": key,
                        "second": second,
                        "diff": d.mean(),
                        "se": d.std(ddof=1) / np.sqrt(len(d)),
                        "better": int((d > 0).sum()),
                        "worse": int((d < 0).sum()),
                    }
                )
    return main, details, paired


def compute(folder, out):
    directory = private_directory(out)
    bank, info = load_bank(folder)
    parent = base.verify()
    require(info == parent["bank"] and not set(DESIGN["seeds"]) & set(PLAN["seeds"]), "Wrong inputs")
    limits = sep.limits(bank)
    results = fits(bank)
    main, records, paired = summarize(results)
    report = {
        "sha256_lf": fingerprints(FILES),
        "n": N,
        "spec": DESIGN,
        "estimation": False,
        "bank": info["kernels"],
        "panel_projections": {k: len(sep.directions(k)) for k in ("PQB", "PQBM")},
        "scores": [base.rounded(t) for t in main if t["seed"] == "pooled"],
        "paired": [base.rounded(t) for t in paired if t["truth"] == "default"],
        "two_point": [
            base.rounded(t) for t in limits if t["case"] == "reference" and t["panel"] in {"PQB", "PQBM"}
        ],
        "caution": "Both estimators are diagnostics. Knowledge of the true measurement rule, one parameter or the sign history is an experiment, never a real input. Bounds are on the average across a pair with separated success sets, using full finite histories and common Gaussian measurement error.",
    }
    return finish(
        directory,
        report,
        {"分种子检验.csv": main, "逐次结果.csv": records, "配对差异.csv": paired, "两点下界.csv": limits},
    )


def verify():
    v = read(audit("sensitivity"))
    check_hashes(v, FILES)
    require(v["n"] == N and not v["estimation"] and v["spec"] == DESIGN, "Inputs")
    require(
        len(v["two_point"]) == 2 * len(DESIGN["pairs"])
        and all(0 <= r["mean_error_at_least"] <= 0.5 for r in v["two_point"]),
        "Bounds",
    )
    for k, t in PLAN["truths"].items():
        scores = [s for s in v["scores"] if s["truth"] == k]
        require(
            len(scores) == 6 + (4 if tuple(t) in grid() else 2) * len(DESIGN["measurements"])
            and all(s["n"] == N for s in scores),
            "Missing history",
        )
    return v


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bank", type=Path)
    cli.add_argument("--out", type=Path)
    a = cli.parse_args()
    require((a.bank is None) == (a.out is None), "Input and output")
    v = compute(a.bank, a.out) if a.bank else verify()
    print(json.dumps({x["method"]: x["both_near"] for x in v["scores"] if x["truth"] == "default"}))
