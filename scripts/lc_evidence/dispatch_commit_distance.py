"""#791. Independent minimum-distance certificates on an already feasible set."""
from pathlib import Path

import numpy as np

from . import dispatch_commit_solver as original


FILES = [Path(original.__file__).resolve(), Path(__file__).resolve()]
TOL = original.TOL
AcceptanceError = original.AcceptanceError


def _solve_a(a, c, objective):
    result = original._linear_program(
        "A", objective, A_ub=a, b_ub=-c, bounds=(None, None),
    )
    return result.x, -result.ineqlin.marginals


def _solve_b(a, c, objective):
    # The explicit dual is max c@y subject to A.T@y=-objective, y>=0.
    # Its equality multipliers are a primal witness in the original units.
    result = original._linear_program(
        "B", -c, A_eq=a.T, b_eq=-objective, bounds=(0.0, None),
    )
    return result.eqlin.marginals, result.x


def _audit(rows, objective, x, y, edition):
    if (x.shape != objective[:-1].shape or y.shape != rows[:, -1].shape
            or not np.isfinite(x).all() or not np.isfinite(y).all() or -np.minimum(y,0.).sum()>TOL):
        raise AcceptanceError(f"{edition} malformed or negative minimization witness")
    # As in the feasibility test, remove roundoff only from dual bound noise.
    # Check the returned nonnegative certificate against the original rows.
    y = np.maximum(y,0.)
    w = np.r_[x, 1.0]
    value = float(objective @ w)
    lower = float(rows[:, -1] @ y + objective[-1])
    stats = {
        "violation": float(np.max(rows @ w, initial=0.0)),
        "stationarity": float(np.max(np.abs(rows[:, :-1].T @ y + objective[:-1]), initial=0.0)),
        "gap": abs(value - lower),
        "lower_bound": lower,
    }
    if not np.isfinite(value) or not np.isfinite(list(stats.values())).all() or max(
        stats[k] for k in ("violation", "stationarity", "gap")
    ) > TOL:
        raise AcceptanceError(f"{edition} minimum LP certificate exceeds tolerance")
    return value, w, y, stats


def minimum(rows, objective, edition):
    """Minimize objective @ w with rows @ w <= 0 and the last coordinate of w equal to 1.

    All other coordinates of w are unrestricted. Return the primal objective,
    its witness w, one nonnegative weight per original row, and certificate
    errors in the submitted units. A and B may return different minimizers
    when the optimal face is not a singleton. Each witness is audited on its own.
    """
    if edition not in ("A", "B"):
        raise ValueError("edition must be A or B")
    rows, objective = np.asarray(rows), np.asarray(objective)
    if (rows.ndim != 2 or rows.shape[1] < 1 or objective.shape != (rows.shape[1],)
            or rows.dtype.kind not in "fiu" or objective.dtype.kind not in "fiu"):
        raise ValueError("provide real rows with a constant column and a matching objective")
    with np.errstate(over="ignore", invalid="ignore"):
        rows, objective = rows.astype(np.float64, copy=False), objective.astype(np.float64, copy=False)
    if not np.isfinite(rows).all() or not np.isfinite(objective).all():
        raise ValueError("rows and objective must be finite in float64")
    a, c, d = rows[:, :-1], rows[:, -1], objective[:-1]
    try:
        with np.errstate(over="raise", invalid="raise"):
            if not len(rows):
                if np.any(d != 0.0):
                    raise AcceptanceError(f"{edition} unbounded unconstrained minimum")
                x, y = np.zeros_like(d), np.zeros_like(c)
            elif not len(d):
                if np.any(c > 0.0):
                    raise AcceptanceError(f"{edition} infeasible constant constraints")
                x, y = np.zeros_like(d), np.zeros_like(c)
            else:
                solve = _solve_a if edition == "A" else _solve_b
                x, y = solve(a, c, d)
            return _audit(rows, objective, x, y, edition)
    except FloatingPointError as error:
        raise AcceptanceError(f"{edition} overflow in minimum LP certificate") from error
