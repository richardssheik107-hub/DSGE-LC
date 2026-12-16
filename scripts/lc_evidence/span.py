"""Linear joint restrictions beyond a small synthetic shock scale. No parameter estimates."""

import argparse
import json
from datetime import date
from math import log
from pathlib import Path

import numpy as np
from scipy import linalg

from . import finite_score as fs
from . import support, support_math
from .finite_kernels import grid, load_bank
from .record import (
    HERE,
    audit,
    check_hashes,
    doc,
    fingerprints,
    finish,
    private_directory,
    read,
    require,
    rows,
)

DESIGN = HERE / "span_scope.json"
PLAN = read(DESIGN)
FILES = [*support.FILES, DESIGN, Path(__file__).resolve(), doc("gfex_extra"), audit("support")]


def project(y, A, R, cross=True):
    """Prewhiten the noise and retain a full orthonormal basis for the left null space."""
    require(A.shape[0] == R.shape[0] == len(y) and np.isfinite(y).all(), "Dimension")
    L = linalg.cholesky(R @ R.T, lower=True)
    u = linalg.solve_triangular(L, y, lower=True)
    X = linalg.solve_triangular(L, A, lower=True)
    size = np.linalg.norm(X, axis=0)
    keep = size > PLAN["zero_norm"]
    require(keep.any(), "Empty operator")
    X = X[:, keep] / size[keep]
    U, s, _ = linalg.svd(X, full_matrices=True)
    ranks = [int(sum(s > s[0] * t)) for t in PLAN["rank_cutoffs"]]
    r = ranks[1]
    q = len(y) - r
    residual = U[:, r:].T @ u
    energy = float(residual @ residual)
    gap = None
    if cross:
        # Pivoted QR of the measurement-unweighted operator, independent of the
        # whitened SVD used above. No parameter or shock path is recovered.
        B = A[:, keep]
        Q, T, _ = linalg.qr(B / np.linalg.norm(B, axis=0), pivoting=True, mode="full")
        d = abs(T.diagonal())
        r2 = int(sum(d > d.max() * PLAN["rank_cutoffs"][1]))
        require(r2 == r, "Rank disagreement")
        Z = Q[:, r:]
        c = Z.T @ y
        projected = Z.T @ R
        check = float(c @ np.linalg.solve(projected @ projected.T, c)) if q else 0.0
        gap = abs(energy - check) / max(1.0, energy)
        require(gap < PLAN["numerical_agreement"], "Second distance calculation")
    return {
        "n": len(y),
        "rank": r,
        "restrictions": q,
        "rank_stable": min(ranks) == max(ranks),
        "rank_at_low_resolution": ranks[0],
        "rank_at_high_resolution": ranks[2],
        "rms_at_low_resolution": float(np.linalg.norm(U[:, ranks[0] :].T @ u) / np.sqrt(len(y) - ranks[0]))
        if ranks[0] < len(y)
        else None,
        "rms_at_high_resolution": float(np.linalg.norm(U[:, ranks[2] :].T @ u) / np.sqrt(len(y) - ranks[2]))
        if ranks[2] < len(y)
        else None,
        "last_nonzero": float(s[r - 1]),
        "first_omitted": float(s[r]) if r < len(s) else 0.0,
        "energy": energy,
        "rms": float(np.sqrt(energy / q)) if q else None,
        "orthogonal_error": gap,
    }


def masks(home, reference):
    name = "paired_prices.csv"
    raw = rows(home / "补采_期货/数据表" / name, read(doc("gfex_extra"))["local_sha256"][name])
    labels, periods = support_math.labels()
    lookup = {fs.WINDOW[k]: i for i, k in enumerate(periods) if labels[i] == "B"}
    all_cases = {}
    for code in PLAN["treatments"]:
        rule = code.split("_")[0]
        field = code.split("_")[-1]
        series = reference.copy()
        series[labels == "B"] = np.nan
        seen = []
        for v in raw:
            if v["method"] != rule:
                continue
            days = (date.fromisoformat(v["expiry_rule_proxy"]) - date.fromisoformat(v["date"])).days
            if "_25_35_" in code and not 25 <= days <= 35:
                continue
            month = v["date"][:7]
            require(month in lookup and np.isnan(series[lookup[month]]), "Month or duplicate")
            seen.append(days)
            series[lookup[month]] = log(float(v[field]) / float(v["spot"]))
        require(len(seen) > 0, "No eligible contracts")
        all_cases[code] = series
    require(np.max(abs(reference - all_cases[PLAN["reference"]])) < 1e-13, "Basis identity")
    common = np.isfinite(all_cases["30d_close"])
    for k in ("10th_close", "10th_settle"):
        all_cases[k + "_common"] = np.where(common, all_cases[k], np.nan)
    return all_cases


def subset(A, Z, y, code, kind, drop=None):
    labels, period = support_math.labels()
    mask = np.isin(labels, list(code)) & np.isfinite(y)
    if drop:
        name, t = drop
        mask &= ~((labels == name) & np.isin(period, [t] if name == "B" else [t, t + 1]))
    K = A[:, : fs.SHOCKS]
    if kind != "fixed":
        K = np.column_stack([K, Z])
    if kind == "free_start_means":
        K = np.column_stack([K, labels[:, None] == list(code)])
    return project(y[mask], K[mask], A[mask, fs.SHOCKS :])


def distribution(data):
    rows = [r["rms"] for r in data if r["rms"] is not None]
    return {
        "n": len(data),
        "informative": len(rows),
        "min_dim": min(r["restrictions"] for r in data),
        "max_dim": max(r["restrictions"] for r in data),
        "rms_range": [min(rows), max(rows)] if rows else None,
    }


def screen(bank, baseline):
    stats = []
    links = fs.method_link("PQBM_profile")
    for index, (rho, sig) in enumerate(grid()):
        raw = fs.raw_load(bank[rho, sig, 0.0, 0.0])
        for v in links:
            A = fs.observed(raw, v)
            res = project(
                baseline, A[:, : fs.SHOCKS], A[:, fs.SHOCKS :], cross=(v == fs.LINK or index % 25 == 0)
            )
            stats.append(dict(rho=rho, scale=sig, loading=v[0], feedback=v[1], noise=v[2], **res))
        if index % 25 == 0:
            print("screen", index, flush=True)
    return stats


def compute(home, cost, folder, out):
    destination = private_directory(out)
    support.verify()
    bank, info = load_bank(folder)
    require(info == read(audit("recovery"))["bank"], "Grid")
    A, Z, _ = support_math.direct(bank)
    require(np.max(abs(A[:, 3 : fs.SHOCKS : 4])) < 1.0e-12, "Collateral direction")
    data, _ = support.levels(home, cost)
    y = data["reference"]
    labels, period = support_math.labels()
    tests = []
    for k in PLAN["orders"]:
        tests.append(dict(case="reference", panel=k, operator="fixed", **subset(A, Z, y, k, "fixed")))
    variants = masks(home, y)
    for tag, series in {**variants, **{k: v for k, v in data.items() if k != "reference"}}.items():
        for kind in PLAN["operators"]:
            tests.append(dict(case=tag, panel="PQBM", operator=kind, **subset(A, Z, series, "PQBM", kind)))
    omitted = []
    for k in fs.LABELS:
        levels = sorted({int(h) for t in period[labels == k] for h in ([t] if k == "B" else [t - 1, t])})
        for t in levels:
            v = subset(A, Z, y, "PQBM", "fixed", (k, t))
            omitted.append(dict(channel=k, month=fs.WINDOW[t], **v))
    scores = screen(bank, y)
    core = [row for row in scores if (row["loading"], row["feedback"], row["noise"]) == fs.LINK]
    maxerr = max(
        r["orthogonal_error"]
        for group in [tests, scores, omitted]
        for r in group
        if r["orthogonal_error"] is not None
    )
    report = {
        "sha256_lf": fingerprints(FILES),
        "design": PLAN,
        "cases": tests,
        "ranges": {
            "grid": distribution(core),
            "all_measurement_scenarios": distribution(scores),
            "drop_one": {k: distribution([v for v in omitted if v["channel"] == k]) for k in fs.LABELS},
        },
        "fixed_grid_linear_only": True,
        "released_real_paths": False,
        "real_estimation": False,
        "unstable_rank_count": sum(
            not u["rank_stable"] for group in [tests, scores, omitted] for u in group
        ),
        "cutoff_sensitive": [
            q for group in [tests, scores, omitted] for q in group if not q["rank_stable"]
        ],
        "max_relative_difference": maxerr,
        "two_method_checks": sum(
            u["orthogonal_error"] is not None for group in [tests, scores, omitted] for u in group
        ),
    }
    return finish(
        destination, report, {"联合限制.csv": tests, "测量情景.csv": scores, "删一水平核验.csv": omitted}
    )


def verify():
    v = read(audit("span"))
    check_hashes(v, FILES)
    require(
        v["design"] == PLAN
        and v["max_relative_difference"] < PLAN["numerical_agreement"]
        and not v["real_estimation"],
        "Scope",
    )
    require(
        all(
            r["n"] == r["rank"] + r["restrictions"] and (r["rms"] is None) == (r["restrictions"] == 0)
            for r in v["cases"]
        ),
        "Projection",
    )
    require(
        v["ranges"]["all_measurement_scenarios"]["n"] == len(grid()) * len(fs.method_link("PQBM_profile")),
        "Grid",
    )
    return v


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("home", "cost", "bank", "out"):
        cli.add_argument("--" + arg, type=Path)
    a = cli.parse_args()
    paths = [a.home, a.cost, a.bank, a.out]
    require(all(paths) or not any(paths), "Missing paths")
    info = compute(*paths) if all(paths) else verify()
    print(json.dumps(info["ranges"]))
