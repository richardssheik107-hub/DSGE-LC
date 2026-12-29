"""#824 shared-support lag versus lead contrast for historical route growth."""
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / "references/lc_evidence_dispatch_industry_placebo_20261229.json"
DYNAMICS = ROOT / "references/lc_evidence_dispatch_industry_dynamics_20261229.json"
FILES = [REG, DYNAMICS, Path(__file__).resolve()]
TOL = 1e-10
MIN_DF = 5


def _growth(level):
    return np.diff(np.log(level), prepend=np.nan)


def _inputs(values, calendar, end):
    if end not in (55, 69):
        raise ValueError("#824 requires the original 55 or 69 levels")
    months = np.asarray(values["month"][:end], dtype=str)
    expected = [f"{2020 + i // 12:04d}-{i % 12 + 1:02d}" for i in range(end)]
    if months.tolist() != expected:
        raise ValueError("#824 months must follow the original consecutive calendar")
    levels = {
        key: np.asarray(values[key][:end], dtype=float)
        for key in ("days", "p", "cpi", "sc", "mica", "salt", "lfp", "install", "ore")
    }
    for name, level in levels.items():
        if level.shape != (end,) or not np.all(np.isfinite(level) & (level > 0)):
            raise ValueError(f"#824 invalid positive level series: {name}")
    days, work, spring = np.asarray([
        [calendar[month][key] for key in ("days", "work", "spring")] for month in months
    ], dtype=float).T
    if not (np.array_equal(days, levels["days"])
            and np.all(np.isfinite(work) & np.isfinite(spring) & (work > 0)
                       & (spring >= 0) & (work + spring <= days))):
        raise ValueError("#824 inconsistent days or invalid official calendar")
    calendar_growth = np.column_stack((
        _growth(days), _growth(work / days), np.diff(spring / days, prepend=np.nan),
    ))
    routes = {
        "relative": _growth(levels["sc"] / (levels["mica"] + levels["salt"])),
        "sc_salt": _growth(levels["sc"] / levels["salt"]),
    }
    demand = {key: _growth(levels[key] / days) for key in ("lfp", "install")}
    prices = {
        "real": {key: _growth(levels[key] / levels["cpi"]) for key in ("p", "ore")},
        "nominal": {key: _growth(levels[key]) for key in ("p", "ore")},
    }
    return months, calendar_growth, routes, demand, prices


def _fit(matrix, response, terms):
    scales = np.linalg.norm(matrix, axis=0)
    scales = np.where(scales > 0, scales, 1.0)
    left, singular, right = np.linalg.svd(matrix / scales, full_matrices=False)
    rank = int(np.count_nonzero(singular > singular[0] * TOL)) if singular.size else 0
    n, columns = matrix.shape
    result = {"n": n, "rank": rank, "columns": columns, "residual_df": n - rank}
    if rank != columns or n - rank < MIN_DF:
        reason = "rank_deficient" if rank != columns else "insufficient_residual_df"
        return dict(result, status=reason, coefficients=None, partial_correlations=None)

    coefficients = (right.T @ ((left.T @ response) / singular)) / scales
    residual_norm = np.linalg.norm(response - matrix @ coefficients)
    # The inverse Gram diagonal is the inverse residual sum of squares of x_j
    # after projecting x_j on the other design columns.
    inverse_diag = np.sum((right.T / singular)**2, axis=1) / scales**2
    conditional = coefficients / np.sqrt(inverse_diag)
    total_norms = np.hypot(conditional, residual_norm)
    return dict(
        result,
        status="ok",
        coefficients={key: float(coefficients[i]) for key, i in terms.items()},
        partial_correlations={
            key: float(conditional[i] / total_norms[i]) if total_norms[i] > 0 else None
            for key, i in terms.items()
        },
    )


def _compare_fit(matrix, response):
    terms = {"demand": matrix.shape[1] - 3, "lag_ore": matrix.shape[1] - 2,
             "lead_ore": matrix.shape[1] - 1}
    fit = _fit(matrix, response, terms)
    criteria = {}
    gaps = {}
    for metric in ("coefficients", "partial_correlations"):
        values = fit[metric]
        lag, lead = (None, None) if values is None else (values["lag_ore"], values["lead_ore"])
        gap = None if lag is None or lead is None else abs(lag) - abs(lead)
        criteria[metric] = {
            "lag_negative": lag is not None and lag < -TOL,
            "lag_stronger_than_lead": gap is not None and gap > TOL,
        }
        gaps[metric] = gap
    passed = fit["status"] == "ok" and all(all(pair.values()) for pair in criteria.values())
    return dict(fit, criteria=criteria, magnitude_gaps=gaps, passed=passed)


def _case(y, demand, prices, core, target, keep):
    previous = target - 1
    matrix = np.column_stack((
        core, y[previous], prices["p"][previous], demand[previous],
        prices["ore"][previous], prices["ore"][target + 1],
    ))
    response = y[target]
    original = _compare_fit(matrix, response)
    simple = _fit(matrix[:, :-1], response, {"demand": matrix.shape[1] - 3,
                                            "lag_ore": matrix.shape[1] - 2})
    simple["lag_ore_change_from_joint"] = {
        metric: (
            simple[metric]["lag_ore"] - original[metric]["lag_ore"]
            if simple[metric] is not None and original[metric] is not None
            and simple[metric]["lag_ore"] is not None and original[metric]["lag_ore"] is not None
            else None
        )
        for metric in ("coefficients", "partial_correlations")
    }
    deletions = {
        block: _compare_fit(matrix[mask], response[mask]) for block, mask in keep.items()
    }
    stable = all(fit["passed"] for fit in deletions.values())
    return {
        "original": original,
        "simple_shared_support": simple,
        "deletions": deletions,
        "stable_deletions": stable,
        "passed": original["passed"] and stable,
    }


def compare(values, calendar, end):
    """Return dated support details and aggregate fits for one frozen prefix."""
    months, calendar_growth, routes, demand, prices = _inputs(values, calendar, end)
    target = np.arange(3, end - 1)
    slices = target[:, None] + np.arange(-3, 2)
    sources = months[slices]
    exclusions = {"2020Q1": np.isin(sources, months[:3]).any(axis=1)}
    for year in sorted({month[:4] for month in months.tolist()}):
        exclusions[year] = np.char.startswith(sources, year).any(axis=1)
    keep = {block: ~deleted for block, deleted in exclusions.items()}

    angle = 2 * np.pi * target / 12
    core = np.column_stack((
        np.ones(len(target)), target, np.sin(angle), np.cos(angle),
        *(calendar_growth[target + offset] for offset in (0, -1, -2, 1)),
    ))
    cases = {
        route: {
            proxy: {
                basis: _case(y, proxy_growth, pricing, core, target, keep)
                for basis, pricing in prices.items()
            }
            for proxy, proxy_growth in demand.items()
        }
        for route, y in routes.items()
    }
    detail = {
        "target_months": months[target].tolist(),
        "source_months": sources.tolist(),
        "excluded_targets": {
            block: months[target[excluded]].tolist() for block, excluded in exclusions.items()
        },
    }
    summary = {
        "levels": end,
        "targets": int(len(target)),
        "retrospective": True,
        "lead_is_diagnostic": True,
        "primary_proxy": "lfp",
        "primary_price_basis": "real",
        "cases": cases,
    }
    return detail, summary
