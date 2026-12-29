"""Independent primal and dual certificates for homogeneous-coordinate rows."""
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog


TOL = 1e-9


class AcceptanceError(ValueError):
    """The LP output could not certify either result at the registered tolerance."""


def _linear_program(edition, objective, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*",
            category=OptimizeWarning,
        )
        result = linprog(
            objective, method="highs-ds",
            options={
                "threads": 1,
                "primal_feasibility_tolerance": 1e-10,
                "dual_feasibility_tolerance": 1e-10,
            },
            **kwargs,
        )
    if not result.success or result.status != 0:
        raise AcceptanceError(f"{edition} HiGHS failed (status {result.status})")
    return result


def _solve_a(a, c):
    """Minimize a common nonnegative slack and read the row duals."""
    m, n = a.shape
    result = _linear_program(
        "A", np.r_[np.zeros(n), 1.0], A_ub=np.column_stack((a, -np.ones(m))),
        b_ub=-c, bounds=[(None, None)] * n + [(0, None)],
    )
    x, t = result.x[:-1], result.x[-1]
    weights = -result.ineqlin.marginals
    slack_price = result.lower.marginals[-1]
    balance = np.array([1.0 - weights.sum() - slack_price])
    return x, t, weights, balance, np.array([slack_price])


def _solve_b(a, c):
    """Maximize the row-dual objective and read the unrestricted primal variables."""
    m, n = a.shape
    result = _linear_program(
        "B", -c, A_ub=np.ones((1, m)), b_ub=[1.0], bounds=(0, None),
        A_eq=a.T if n else None, b_eq=np.zeros(n) if n else None,
    )
    x = result.eqlin.marginals
    t = -result.ineqlin.marginals[0]
    balance = -c - (a @ x - t) - result.lower.marginals
    return x, t, result.x, balance, result.lower.marginals


def _positive_max(values):
    return float(np.max(values, initial=0.0))


def _audit(a, c, result, edition):
    x, t, weights, balance, lower_marginals = result
    if x.shape != (a.shape[1],) or weights.shape != c.shape or not all(
        np.all(np.isfinite(v)) for v in result
    ):
        raise AcceptanceError(f"{edition} nonfinite or malformed LP output")

    residual = a @ x + c
    weight_sum = weights.sum()
    lower = float(weights @ c)
    stats = {
        "original_violation": _positive_max(residual),
        "phase_violation": max(_positive_max(residual - t), float(-t)),
        "stationarity": max(_positive_max(abs(a.T @ weights)), _positive_max(abs(balance))),
        "weight_error": max(_positive_max(-weights), float(weight_sum - 1.0),
                            _positive_max(-lower_marginals)),
        "gap": abs(float(t) - lower),
        "lower_bound": lower,
        "slack": float(t),
    }
    if not np.isfinite(list(stats.values())).all() or max(
        stats[name] for name in ("phase_violation", "stationarity", "weight_error", "gap")
    ) > TOL:
        raise AcceptanceError(f"{edition} LP audit exceeds tolerance")

    if stats["original_violation"] <= TOL and lower <= TOL:
        stats["violation"] = stats["original_violation"]
        return True, np.r_[x, 1.0], stats
    if lower <= TOL or stats["original_violation"] <= TOL:
        raise AcceptanceError(f"{edition} unresolved within the acceptance tolerance")

    # A strictly positive slack requires the row dual weights to sum to one.
    if abs(weight_sum - 1.0) > TOL or float(np.maximum(-weights, 0.0).sum()) > TOL:
        raise AcceptanceError(f"{edition} invalid Farkas weights")
    # Round bound noise away before normalizing, then verify this actual witness.
    proof = np.maximum(weights, 0.0)
    proof /= proof.sum()
    stats["stationarity"] = max(stats["stationarity"], _positive_max(abs(a.T @ proof)))
    stats["weight_error"] = max(stats["weight_error"], abs(float(proof.sum()) - 1.0))
    stats["lower_bound"] = float(proof @ c)
    stats["gap"] = max(stats["gap"], abs(float(t) - stats["lower_bound"]))
    if not np.isfinite(list(stats.values())).all() or stats["lower_bound"] <= TOL or max(
        stats[name] for name in ("stationarity", "weight_error", "gap")
    ) > TOL:
        raise AcceptanceError(f"{edition} invalid normalized Farkas certificate")
    stats["violation"] = stats["phase_violation"]
    return False, proof, stats


def solve(rows, edition):
    """Certify `rows[:, :-1] @ x + rows[:, -1] <= 0` at absolute tolerance 1e-9.

    Return (feasible, witness, stats). The feasible witness appends an exact
    one to x. The infeasible witness has nonnegative row weights summing to
    one, negligible stationarity residual and a lower bound strictly above
    TOL. All statistics use the submitted row units. On rejection,
    `violation` measures the slack problem's primal violation.
    """
    array = np.asarray(rows)
    if edition not in ("A", "B"):
        raise ValueError("edition must be A or B")
    if array.ndim != 2 or array.shape[1] < 1 or array.dtype.kind != "f":
        raise ValueError("rows must be a two-dimensional float array with a constant column")
    with np.errstate(over="ignore", invalid="ignore"):
        array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError("the submitted float64 rows must be finite")

    a, c = array[:, :-1], array[:, -1]
    if not len(array):
        result = (np.zeros(a.shape[1]), 0.0, np.zeros(0), np.zeros(0), np.zeros(0))
        return _audit(a, c, result, edition)
    run = _solve_a if edition == "A" else _solve_b
    try:
        with np.errstate(over="raise", invalid="raise"):
            return _audit(a, c, run(a, c), edition)
    except FloatingPointError as error:
        raise AcceptanceError(f"{edition} overflow in LP audit") from error
