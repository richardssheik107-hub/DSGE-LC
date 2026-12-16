"""Two-point information limits and a sign-aware finite-law criterion."""

import itertools
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr

from . import finite_score as fs
from .record import read, require

SPEC = Path(__file__).with_name("sensitivity_scope.json")
DESIGN = read(SPEC)


def lower(A, B, n):
    """Let y=A_s u + A_e e, with independent signs u and standard normals e.
    Give a test the entire sign vector u. Either parameter now implies a normal
    mean with common positive definite noise covariance R. Even after this gift,
    equal-prior optimal classification error is E Phi(-||D u||/2), D =
    chol(R)^(-1)(A_s - B_s). By convexity on the nonnegative half-line,
    monotonicity and E(uu')=I this is at least Phi(-||D||_F/2).

    If the two joint success sets do not intersect, a test that accepts the first
    parameter exactly on its success set can err only if recovery fails. Thus the
    displayed bound holds for average failure at these two parameter points, even
    for procedures using all sign information. It applies only to this experiment.
    """
    r = A[:, n:] @ A[:, n:].T
    require(
        A.shape == B.shape and np.allclose(r, B[:, n:] @ B[:, n:].T, rtol=0, atol=1.0e-15), "Unequal errors"
    )
    d = solve_triangular(np.linalg.cholesky(r), A[:, :n] - B[:, :n], lower=True)
    distance = float(np.linalg.norm(d))
    return distance, float(ndtr(-distance / 2))


def disjoint(a, b):
    return abs(a[0] - b[0]) > 0.20 + 1e-12 or min(a[1], b[1]) * 1.25 < max(a[1], b[1]) * 0.75 - 1e-12


def limits(bank):
    rows = []
    for name, a, b in DESIGN["pairs"]:
        require(disjoint(a, b), "Proximity sets overlap")
        for case, sd in DESIGN["measurements"].items():

            def load(v, sd=sd):
                rho, sig, lam = v
                return fs.observed(fs.raw_load(bank[rho, sig, 0.0, 0.0]), (lam, fs.LINK[1], sd))

            A, B = load(a), load(b)
            for panel in ("P", "PQ", "PQB", "PQBM"):
                k = fs.view(panel)
                d, err = lower(A[k], B[k], fs.SHOCKS)
                rows.append(
                    {
                        "case": case,
                        "M_error": sd,
                        "pair": name,
                        "panel": panel,
                        "rho1": a[0],
                        "sigma1": a[1],
                        "lambda1": a[2],
                        "rho2": b[0],
                        "sigma2": b[1],
                        "lambda2": b[2],
                        "distance": d,
                        "mean_error_at_least": err,
                    }
                )
            if name == "scale_alias":
                require(abs(rows[-1]["distance"] - rows[-2]["distance"]) < 1.0e-10, "Scale cancellation")
    return rows


def directions(panel):
    names = []
    for label in panel:
        # Timestamp means the end date for differences, the level date otherwise.
        for pick in fs.DATES[label]:
            names.append((label, int(np.flatnonzero(pick > 0).item())))
    w = np.array([1 / DESIGN["projection_scales"][k] for k, _ in names])
    unit = np.diag(w)
    vec = list(unit)
    for i, j in itertools.combinations(range(len(names)), 2):
        a, t = names[i]
        b, v = names[j]
        if t == v or (a == b and abs(t - v) in DESIGN["lags"]):
            vec.extend(((unit[i] + unit[j]) / np.sqrt(2), (unit[i] - unit[j]) / np.sqrt(2)))
    return np.vstack([np.asarray(vec) * u for u in DESIGN["projection_frequencies"]])


def characteristic(V, A, n):
    # E cos(v'y) is real. The expected sine component vanishes at every candidate.
    z = V @ A
    return np.prod(np.cos(z[:, :n]), axis=1) * np.exp(-0.5 * np.sum(z[:, n:] ** 2, axis=1))


def characteristic_loss(target, observed):
    # Subtract ||observed||^2, constant over the grid.
    return (target**2).sum() - 2 * (target @ observed)
