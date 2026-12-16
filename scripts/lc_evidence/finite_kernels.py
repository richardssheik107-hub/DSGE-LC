"""Compact finite loading bank for synthetic recovery. This module never reads market values."""

import argparse
import itertools
from dataclasses import replace
from pathlib import Path

import numpy as np

from model.dsge.linear_re import linear_irfs, select_portfolio
from model.dsge.local_projection import LocalProjection
from model.dsge.parameters import Parameters

from .record import (
    HERE,
    ROOT,
    digest,
    fingerprints,
    private_directory,
    read,
    require,
    write_csv,
    write_json,
)

DESIGN = HERE / "recovery_scope.json"
PLAN = read(DESIGN)
T = PLAN["T"]
LIMITS = PLAN["thresholds"]
FILES = [
    Path(__file__).resolve(),
    DESIGN,
    *(
        ROOT / "model/dsge" / f
        for f in [
            "local_projection.py",
            "linear_re.py",
            "steady_state.py",
            "parameters.py",
            "residuals.py",
            "economy.py",
            "state.py",
            "shocks.py",
        ]
    ),
]
REFERENCE = Parameters()


def grid():
    return list(itertools.product(PLAN["rho"], PLAN["sigma"]))


def nodes():
    base = tuple(PLAN["truths"]["default"])
    require(
        base == (REFERENCE.shock_persistence[1], REFERENCE.shock_scales[1]), "Default calibration changed"
    )
    for r, s in dict.fromkeys([*grid(), *(tuple(v) for v in PLAN["truths"].values())]):
        yield (r, s, 0.0, 0.0)
    for h in PLAN["derivative_steps"]:
        for i, d in itertools.product(range(4), [-h, h]):
            r, s = base
            yield (
                r + (d if i == 0 else 0),
                s * np.exp(d if i == 1 else 0),
                d if i == 2 else 0,
                d if i == 3 else 0,
            )


def solve_one(point):
    rho, sigma, omega_shift, pj_shift = point
    a = list(REFERENCE.shock_persistence)
    a[1] = rho
    b = list(REFERENCE.shock_scales)
    b[0] *= np.exp(omega_shift)
    b[2] *= np.exp(pj_shift)
    b[1] = sigma
    m = LocalProjection(replace(REFERENCE, shock_persistence=tuple(a), shock_scales=tuple(b)))
    result = select_portfolio(m)
    s = result["solution"]
    roots = s["closed_eigenvalues"]
    neutral = int((abs(roots - 1) < LIMITS["neutral"]).sum())
    maxroot = float(max(abs(roots)))
    ir = linear_irfs(m, s, T - 1)["rows"]
    impulses = np.empty((T, 4, 4))
    require(len(ir) == 4 * T, "Incomplete horizon")
    for row in ir:
        i = row["month"]
        j = m.p.shock_names.index(row["shock"])
        p = row["P_percent"] / 100
        impulses[i, :, j] = [
            p,
            row["Q_percent"] / 100,
            row["F_percent"] / 100 - p,
            sigma * rho**i if j == 1 else 0,
        ]
    require(np.all(np.isfinite(impulses)) and abs(impulses[:, :, 3]).max() < 1.0e-10, "Shock or regime")
    require(neutral == 3 and maxroot < LIMITS["maximum_root"], "Check neutral roots")
    require(
        s["linear_equation_max_residual"] < LIMITS["linear"]
        and result["portfolio_scaled_residual"] < LIMITS["portfolio"],
        "Linear criterion",
    )
    values = {
        "rho": rho,
        "sigma": sigma,
        "omega_shift": omega_shift,
        "pj_shift": pj_shift,
        "neutral": neutral,
        "maxroot": maxroot,
        "linear": s["linear_equation_max_residual"],
        "portfolio": result["portfolio_scaled_residual"],
        "solver_success": result["portfolio_solver_success"],
        "graph": s["graph_condition_number"],
        "collateral": result["zero_risk_anchor_collateral_slack"],
    }
    return impulses, values


def build(folder):
    out = private_directory(folder)
    hashes = fingerprints(FILES)
    items = list(nodes())
    require(len(items) == len(set(items)), "Grid duplication")
    bank = []
    report = []
    for i, point in enumerate(items):
        impulse, checks = solve_one(point)
        bank.append(impulse)
        report.append(checks)
        if i % 20 == 0:
            print(i + 1, len(items), flush=True)
    require(hashes == fingerprints(FILES), "Kernel sources changed")
    write_csv(out / "grid.csv", report)
    with (out / "kernels.npz").open("xb") as f:
        np.savez_compressed(f, points=np.array(items), bank=np.array(bank))
    write_json(
        out / "grid.json",
        {
            "sha256_lf": hashes,
            "n": len(items),
            "kernels": digest(out / "kernels.npz"),
            "csv": digest(out / "grid.csv"),
            "maximum_linear": float(max(r["linear"] for r in report)),
            "maximum_portfolio": float(max(r["portfolio"] for r in report)),
            "solver_reported_success": sum(int(r["solver_success"]) for r in report),
            "minimum_collateral": float(min(r["collateral"] for r in report)),
            "maximum_root": float(max(r["maxroot"] for r in report)),
            "history_fitted": False,
        },
    )


def load_bank(folder):
    info = read(folder / "grid.json")
    require(
        info["sha256_lf"] == fingerprints(FILES)
        and info["kernels"] == digest(folder / "kernels.npz")
        and info["csv"] == digest(folder / "grid.csv"),
        "Wrong loading bank",
    )
    with np.load(folder / "kernels.npz", allow_pickle=False) as f:
        require(np.array_equal(f["points"], list(nodes())), "Wrong grid")
        bank = {tuple(v): x for v, x in zip(f["points"], f["bank"], strict=True)}
    return bank, info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    build(cli.parse_args().out)
