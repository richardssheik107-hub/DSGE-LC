"""Forecast directions using a linear projection, score under the nonlinear generator.

With equally likely signs, even knowledge of every *other* sign leaves a
binary discrimination problem in Gaussian measurement noise. Conditional
accuracy after whitening is Phi(||Y_plus - Y_minus||/2). Each four-arm
group identifies both such comparisons without declaring shocks exclusive.

The projection is optimal for linear squared loss under its stated working
law, not Bayes optimal for binary signs under the nonlinear generator.
"""

from functools import lru_cache

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr

from . import finite_score as fs
from .record import require
from .sign_history import ARMS, PLAN, G, N, T

METRICS = ("demand", "cost", "joint", "oracle_demand", "oracle_cost")

LABELS = np.tile(ARMS, (G * 4, 1))
PAIRS = np.arange(N).reshape(-1, 4)


def design(name, raw, levels):
    """The calendar belongs to the end of a difference, without release delays."""
    require(name in PLAN["designs"], "Unknown design")
    fields = name if name in ["P", "PQ", "PQB", "PQM", "PQBM"] else "PQBM"
    dates = fs.DATES.copy()
    if name == "complete_M":
        dates["M"] = dates["P"]
    a = raw.copy()
    for i, k in enumerate("PQB"):
        if name == "precise_" + k:
            a[i, :, fs.SHOCKS :] *= PLAN["precision_factor"]
    lam, g, noise = fs.LINK
    if name == "precise_M":
        noise *= PLAN["precision_factor"]
    if name == "unit_M":
        g = 0.0
    if name == "noisy_M":
        noise *= 2.0
    if name == "smaller_link":
        lam *= 0.5

    def panel(feedback):
        m = lam * a[3] + feedback * a[0]
        m[:, -T:] += noise * np.eye(T)
        out = {k: v for k, v in zip(fs.LABELS, [*a[:3], m], strict=True)}
        return np.vstack([dates[k] @ out[k] for k in fields])

    A = panel(g)
    if name == "PQBM":
        require(np.array_equal(A, fs.observed(raw)), "Reference measurement")
    classifier = panel(0.0) if name == "ignore_price" else A
    observed = {
        k: v for k, v in zip(fs.LABELS, [*levels[:3], lam * levels[3] + g * levels[0]], strict=True)
    }
    y = np.vstack([dates[k] @ observed[k] for k in fields])
    ends = np.concatenate([np.argmax(dates[k], axis=1) for k in fields])
    require(len(A) == len(y) == len(ends) and A.shape == classifier.shape, "Shape")
    return ends, y, A, classifier


@lru_cache(None)
def quadrature(n):
    z, w = np.polynomial.legendre.leggauss(n)
    return ((1 + z) / 2)[:, None], w / 2


def bivariate(a, b, rho, n=32):
    """Bivariate standard normal probability by the sine change of variable.

    Differentiate with respect to correlation and integrate from independence.
    At either rank-one endpoint use the one-dimensional event exactly.
    """
    a, b, rho = np.broadcast_arrays(a, b, rho)
    require(a.ndim == 1 and np.all(abs(rho) <= 1 + 5e-14), "Correlation")
    lo = np.maximum(0, ndtr(a) + ndtr(b) - 1)
    hi = np.minimum(ndtr(a), ndtr(b))
    theta = np.arcsin(rho.clip(-1, 1))
    z, w = quadrature(n)
    s = np.sin(z * theta)
    vals = ndtr(a) * ndtr(b) + theta / (2 * np.pi) * (
        w @ np.exp(-0.25 * ((a - b) ** 2 / (1 - s) + (a + b) ** 2 / (1 + s)))
    )
    vals = np.where(rho >= 1 - 1e-14, hi, np.where(rho <= -1 + 1e-14, lo, vals))
    return vals


def oracle(whitened):
    scores = []
    for j in range(2):
        minus, plus = [PAIRS[:, ARMS[:, j] == k].ravel() for k in (-1, 1)]
        require(np.array_equal(LABELS[minus, 1 - j], LABELS[plus, 1 - j]), "Changed other sign")
        distance = np.linalg.norm((whitened[:, plus] - whitened[:, minus]) / 2, axis=0)
        correct = np.empty(N)
        correct[plus] = correct[minus] = ndtr(distance)
        scores.append(correct)
    return np.column_stack(scores)


def evaluate(signal, noise, model, t):
    """Exactly integrate noise in each direction and use paired calendar draws."""
    n = len(signal)
    if n == 0:
        return (np.tile([0.5, 0.5, 0.25, 0.5, 0.5], (G, 1)), 0.0, 0.0, [True, True], 0.0)
    covariance = model @ model.T
    cols = model[:, 4 * t : 4 * t + 2]
    root = np.linalg.cholesky(covariance)
    u = solve_triangular(root, cols, lower=True)
    w = solve_triangular(root.T, u, lower=False).T
    defect = float(abs(w @ covariance - cols.T).max())
    require(defect < 1e-11, "Projection equation")
    eps = w @ noise
    sd = np.linalg.norm(eps, axis=1)
    zero = sd == 0.0
    z = (w @ signal).T * LABELS / np.where(zero, 1.0, sd)
    require(not zero.any() or np.all(z[:, zero] == 0), "Deterministic sign")
    correlation = 0.0 if zero.any() else np.dot(eps[0], eps[1]) / (sd[0] * sd[1])
    rho = LABELS[:, 0] * LABELS[:, 1] * correlation
    rates = ndtr(z)
    coarse = bivariate(z[:, 0], z[:, 1], rho)
    joint = bivariate(z[:, 0], z[:, 1], rho, 64)
    if np.max(abs(coarse - joint)) > 1e-11:
        coarse = joint
        joint = bivariate(z[:, 0], z[:, 1], rho, 128)
    gap = float(np.max(abs(coarse - joint)))
    require(gap < 1e-8, "Joint probability integration")
    require(
        (joint >= np.maximum(rates.sum(axis=1) - 1, 0) - 1e-10).all()
        and (joint <= rates.min(axis=1) + 1e-10).all(),
        "Joint bounds",
    )
    # Conditional on all other histories, this covariance has only observation errors.
    R = noise @ noise.T
    white = solve_triangular(np.linalg.cholesky(R), signal, lower=True)
    upper = oracle(white)
    scores = np.column_stack([rates, joint, upper]).reshape(G, 4, 4, len(METRICS)).mean(axis=2)
    # In each realized history the oracle dominates after balancing the four signs.
    require(float((scores[:, :, :2] - scores[:, :, 3:]).max()) < 2e-12, "Exceeded conditional oracle")
    return scores.mean(axis=1), gap, defect, zero.tolist(), float(abs(correlation))


def stats(blocks):
    """Each date is stratified and has an independent random stream."""
    require(blocks.shape == (T, G, len(METRICS)), "Every calendar month")
    mean = blocks.mean(axis=(0, 1))
    se = np.sqrt(blocks.var(axis=1, ddof=1).sum(axis=0) / G) / T
    return {
        **dict(zip(METRICS, mean, strict=True)),
        **{"se_" + k: v for k, v in zip(METRICS, se, strict=True)},
    }
