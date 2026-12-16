"""Check scale compatibility without fitting the market history or changing shocks."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import finite_score as fs
from . import support_math as sm
from .finite_kernels import FILES as KERNEL
from .finite_kernels import grid, load_bank
from .record import (
    HERE,
    ROOT,
    audit,
    check_hashes,
    doc,
    fingerprints,
    finish,
    measurement,
    private_directory,
    read,
    require,
    rows,
)

PLAN = sm.PLAN
FILES = [
    *KERNEL,
    Path(__file__).resolve(),
    sm.SPEC,
    HERE / "support_math.py",
    HERE / "finite_score.py",
    audit("recovery"),
    doc("measurement"),
    audit("cost"),
    ROOT / "docs/22_calibration_observation_map_20261210.md",
]
MODES = ["fixed", "initial", "means", "season"]


def levels(home, cost):
    ledger = measurement(home, "联合观察月表.csv")
    name = "五项水平.csv"
    partial = rows(cost / name, read(audit("cost"))["local_sha256"][name])
    require(
        [r["month"] for r in ledger] == [r["month"] for r in partial] == fs.WINDOW, "Retrospective window"
    )

    def numbers(table, key):
        return np.array([float(q[key]) if q[key] else np.nan for q in table])

    cpi = numbers(ledger, "cpi")
    require(np.allclose(cpi, numbers(partial, "cpi"), rtol=0, atol=1e-14), "Deflator")
    basis = numbers(ledger, "basis_log")
    mask = np.isfinite(basis)
    expected = np.array([i in np.flatnonzero(fs.DATES["B"].sum(axis=0)) for i in range(fs.T)])
    require(np.array_equal(expected, mask), "Basis dates")
    require(
        np.allclose(
            basis[mask],
            np.log(numbers(ledger, "futures_paired")[mask] / numbers(ledger, "spot_paired")[mask]),
            atol=1e-14,
            rtol=0,
        ),
        "Sign or price",
    )
    M = numbers(partial, "sichuan5")
    require(
        [k for k, y in zip(fs.WINDOW, M, strict=True) if not np.isfinite(y)]
        == fs.PLAN["unobserved_cost_levels"],
        "Basket dates",
    )
    results = {}
    for key, (deflator, output) in PLAN["cases"].items():
        denom = np.ones(len(ledger)) if deflator == "one" else numbers(ledger, deflator)
        q = numbers(ledger, output)
        p = numbers(ledger, "P")
        require(
            np.all(denom > 0) and np.all(p > 0) and np.nanmin(q) > 0 and np.nanmin(M) > 0, "Positive levels"
        )
        # Differences on adjacent dates only. Never multiply a dense zero by NaN.
        cost_changes = np.diff(np.log(M / denom))
        y = np.r_[
            np.diff(np.log(p / denom)),
            np.diff(np.log(q)),
            basis[mask],
            cost_changes[np.isfinite(cost_changes)],
        ]
        require(np.isfinite(y).sum() == (116 if output != "Q_same" else 114), "Observed contrast count")
        results[key] = y
    terms = numbers(ledger, "days_to_expiry")[mask]
    return results, [int(terms.min()), int(terms.max())]


def compute(home, cost, folder, out):
    destination = private_directory(out)
    bank, info = load_bank(folder)
    require(info == read(audit("recovery"))["bank"], "Response map mismatch")
    data, span = levels(home, cost)
    A, Z, gap = sm.direct(bank)
    labels, periods = sm.labels()
    dates = np.array(fs.WINDOW)[periods]
    results = []
    private = []
    projections = []
    checks = []
    grid_rows = []
    for case, y in data.items():
        for code in PLAN["panels"]:
            mask = np.isin(labels, list(code)) & np.isfinite(y)
            for mode in MODES:
                fit, w = sm.solve(y, A, Z, mask, mode)
                results.append(dict(case=case, panel=code, mode=mode, **fit))
                if case == "reference":
                    for i, c in zip(np.flatnonzero(mask), w, strict=True):
                        private.append(
                            {
                                "panel": code,
                                "mode": mode,
                                "channel": labels[i],
                                "end": dates[i],
                                "weight": c,
                            }
                        )
            if len(code) == 1:
                summary, required = sm.envelope(y[mask], A[mask, : fs.SHOCKS], A[mask, fs.SHOCKS :])
                for i, value in zip(np.flatnonzero(mask), required, strict=True):
                    private.append(
                        {
                            "panel": code,
                            "mode": case + "_individual_radius",
                            "channel": labels[i],
                            "end": dates[i],
                            "weight": value,
                        }
                    )
                projections.append(dict(case=case, panel=code, **summary))
    baseline = data["reference"]
    # Removing an underlying level affects both adjacent changes including the one dated t+1.
    for channel in "PQ":
        for j, month in enumerate(fs.WINDOW):
            mask = (labels == channel) & (periods != j) & (periods != j + 1)
            fit, _ = sm.solve(baseline, A, Z, mask, "season")
            require(fit["n"] == 34 - (1 if j in (0, fs.T - 1) else 2), "Removed wrong changes")
            checks.append(dict(channel=channel, omitted_level=month, **fit))
    for rho, sigma in grid():
        M = fs.observed(fs.raw_load(bank[rho, sigma, 0.0, 0.0]))
        for channel in fs.LABELS:
            mask = labels == channel
            fit, _ = sm.envelope(baseline[mask], M[mask, : fs.SHOCKS], M[mask, fs.SHOCKS :])
            grid_rows.append(dict(panel=channel, rho=rho, sigma=sigma, **fit))

    def limits(xs):
        return [round(float(min(xs)), 6), round(float(max(xs)), 6)]

    def brief(r):
        return {k: round(v, 7) if isinstance(v, float) else v for k, v in r.items()}

    maxdiff = max(r["gap"] for r in results + checks)
    channel_summary = {}
    for code in fs.LABELS:
        best = [r for r in grid_rows if r["panel"] == code]
        channel_summary[code] = {
            "fixed": next(brief(r) for r in projections if r["case"] == "reference" and r["panel"] == code),
            "outside_grid_range": limits([r["outside_box"] for r in best]),
            "fixed_worst_grid_range": limits([r["worst"] for r in best]),
            "season_cases_lower_range": limits(
                [r["lower"] for r in results if r["panel"] == code and r["mode"] == "season"]
            ),
            "drop_one_level_lower_range": limits([r["lower"] for r in checks if r["channel"] == code])
            if code in "PQ"
            else None,
        }
    report = {
        "sha256_lf": fingerprints(FILES),
        "design": PLAN,
        "loading_gap": gap,
        "maximum_certificate_gap": maxdiff,
        "baseline": [brief(r) for r in results if r["case"] == "reference"],
        "channels": channel_summary,
        "paired_days_to_expiry": span,
        "leave_one_level_checks": len(checks),
        "grid_points": len(grid()),
        "linear_only": True,
        "recovered_actual_shocks": False,
        "estimated": False,
        "economic_law_changed": False,
        "interpretation": "Use as a diagnostic of the distance between synthetic and observed scales. A bound in units of assumed measurement noise is not an estimated observation error. It does not reject the economic equations or certify validity of large shocks. Only aggregate summaries leave the private directory.",
    }
    return finish(
        destination,
        report,
        {
            "全路径上下界.csv": results,
            "逐条包络汇总.csv": projections,
            "剔除一个水平值.csv": checks,
            "合成网格包络.csv": grid_rows,
            "本地对偶权重与逐期半径.csv": private,
        },
    )


def verify():
    r = read(audit("support"))
    check_hashes(r, FILES)
    require(
        r["design"] == PLAN
        and r["maximum_certificate_gap"] < PLAN["certificate_tolerance"]
        and r["loading_gap"] < 1e-11,
        "Certificate",
    )
    require(
        r["leave_one_level_checks"] == 2 * fs.T and r["grid_points"] == len(grid()) and not r["estimated"],
        "Scope",
    )
    for code in PLAN["panels"]:
        v = [x for x in r["baseline"] if x["panel"] == code]
        require(
            [t["mode"] for t in v] == MODES
            and np.all(np.diff([t["lower"] for t in v]) < PLAN["certificate_tolerance"]),
            "Non-nested support",
        )
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ["home", "cost", "bank", "out"]:
        cli.add_argument("--" + arg, type=Path)
    a = cli.parse_args()
    paths = [a.home, a.cost, a.bank, a.out]
    require(all(paths) or not any(paths), "Missing local directory")
    r = compute(*paths) if all(paths) else verify()
    print(json.dumps(r["channels"]))
