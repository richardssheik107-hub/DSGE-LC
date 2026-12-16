"""Finite covariance experiment. No unconditional moments or stationarity assumption."""

import itertools

import numpy as np
from scipy.linalg import solve_triangular

from .finite_kernels import PLAN, T
from .record import months, require

METHODS = PLAN["methods"]
LABELS = "PQBM"
SHOCKS = T * 4
WINDOW = months(*PLAN["months"])
BASE = tuple(PLAN["truths"]["default"]) + (0.0, 0.0)
LINK = tuple(PLAN["nuisance"][k] for k in ("lambda", "g", "error"))
COORDS = PLAN["coordinates"]


def selection():
    valid = set(WINDOW) - set(PLAN["unobserved_cost_levels"])
    basis = set(months(*PLAN["futures"]))
    idx = np.arange(T)
    d = np.diff(np.eye(T), axis=0)
    return {
        "P": d,
        "Q": d,
        "B": np.eye(T)[[m in basis for m in WINDOW]],
        "M": d[[WINDOW[i] in valid and WINDOW[i - 1] in valid for i in idx[1:]]],
    }


DATES = selection()
SLICES = {}
first = 0
for label, mat in DATES.items():
    SLICES[label] = slice(first, first + len(mat))
    first += len(mat)


def view(method):
    code = method.split("_")[0]
    if code == "M":
        return SLICES["M"]
    return np.r_[tuple(np.arange(SLICES[k].start, SLICES[k].stop) for k in code)]


def raw_load(impulse):
    require(impulse.shape == (T, 4, 4), "Impulse shape")
    A = np.zeros((4, T, 2 * SHOCKS))
    for t in range(T):
        A[:, t, : 4 * (t + 1)] = impulse[t::-1].transpose(1, 0, 2).reshape(4, -1)
    for k, s in enumerate(LABELS[:3]):
        A[k, :, SHOCKS + k * T : SHOCKS + (k + 1) * T] = np.eye(T) * PLAN["errors"][s]
    return A


def observed(A, links=LINK):
    lam, g, noise = links
    require(lam > 0 and noise > 0, "Observation parameters")
    m = lam * A[3] + g * A[0]
    m[:, -T:] += np.eye(T) * noise
    return np.vstack([DATES[k] @ x for k, x in zip(LABELS, [*A[:3], m], strict=True)])


def shock_draws(seed, reps):
    rand = np.random.default_rng(seed)
    e = rand.choice([-1.0, 1.0], (SHOCKS, reps))
    return np.vstack([e, rand.standard_normal((SHOCKS, reps))])


def perturb(k, d):
    v = list(BASE) + list(LINK)
    if k == 0 or k == 5:
        v[k] += d
    elif k in [2, 3]:
        v[k] = d
    else:
        v[k] *= np.exp(d)
    return tuple(v[:4]), tuple(v[4:])


def covariance(bank, k, step):
    key, links = perturb(k, step)
    a = observed(raw_load(bank[key]), links)
    return a @ a.T


def information(A, derivatives, sign_count):
    # Exact mean derivative G and covariance V of the Gaussian covariance score.
    # The fourth cumulants of independent signs are -2; the Gaussian columns contribute 0.
    c = A @ A.T
    l = np.linalg.cholesky(c)
    whitening = solve_triangular(l, np.eye(len(l)), lower=True)
    v = whitening @ A[:, :sign_count]
    b = np.stack([whitening @ d @ whitening.T for d in derivatives])
    vec = b.reshape(len(b), -1)
    h = ((b @ v) * v[None, :, :]).sum(axis=1)
    G = 0.5 * vec @ vec.T
    V = G - 0.5 * h @ h.T
    require(np.linalg.eigvalsh(V).min() > -1.0e-8, "Indefinite score")
    return G, V, b, v


def condition(G, V):
    vals = np.linalg.eigvalsh(G)
    rank = int((vals > vals[-1] * PLAN["thresholds"]["rcond"]).sum())
    r = {
        "rank": rank,
        "k": len(G),
        "eigen_ratio": float(max(0, vals[0]) / vals[-1]),
        "rho_se": None,
        "log_sigma_se": None,
        "correlation": None,
        "rho_naive": None,
        "log_sigma_naive": None,
    }
    if rank == len(G):
        inv = np.linalg.inv(G)
        full = inv @ V @ inv
        s = np.sqrt(np.diag(full))
        r.update(
            rho_se=s[0],
            log_sigma_se=s[1],
            correlation=full[0, 1] / (s[0] * s[1]),
            rho_naive=np.sqrt(inv[0, 0]),
            log_sigma_naive=np.sqrt(inv[1, 1]),
        )
    return r


def profiles(bank):
    a0 = observed(raw_load(bank[BASE]))
    d = []
    for h in PLAN["derivative_steps"]:
        d.append([(covariance(bank, k, h) - covariance(bank, k, -h)) / (2 * h) for k in range(len(COORDS))])
    discrepancy = [np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-18) for x, y in zip(*d, strict=True)]
    result = []
    matrices = []
    for code in ("P", "PQ", "PQB", "PQM", "PQBM", "M"):
        idx = view(code)
        deriv = [M[idx][:, idx] for M in d[-1]]
        a = a0[idx]
        g, v, _, _ = information(a, deriv, SHOCKS)
        for i, j in itertools.product(range(len(COORDS)), repeat=2):
            matrices.append({"panel": code, "i": COORDS[i], "j": COORDS[j], "G": g[i, j], "V": v[i, j]})
        for name, cols in [
            ("only_cost", [0, 1]),
            ("other_scales", [0, 1, 2, 3]),
            ("unknown_link", [0, 1, 4, 5, 6]),
            ("nuisance_all", list(range(7))),
        ]:
            if "M" not in code and any(i >= 4 for i in cols):
                continue
            grid = np.ix_(cols, cols)
            result.append(dict(panel=code, profile=name, n=len(a), **condition(g[grid], v[grid])))
    return result, matrices, dict(zip(COORDS, discrepancy, strict=True))


def criterion(A, points):
    # n by n Cholesky whitening. All columns are independent replicates conditional on parameters.
    c = A @ A.T
    l = np.linalg.cholesky(c)
    w = solve_triangular(l, np.eye(len(A)), lower=True)
    z = w @ points
    half_logdet = np.log(np.diag(l)).sum()
    return half_logdet + 0.5 * np.einsum("ij,ij->j", z, z), w, half_logdet


def exact_gap(w, half_logdet, truth):
    # Population criterion difference over a single finite data history, exact for signs too.
    log0 = np.linalg.slogdet(truth @ truth.T)[1] / 2
    return half_logdet - log0 + 0.5 * ((w @ truth) ** 2).sum() - 0.5 * len(w)


def method_link(method):
    if method == "PQBM_ignore_price":
        return [(LINK[0], 0.0, LINK[2])]
    if method == "PQBM_profile":
        keys = PLAN["nuisance_grid"]
        return list(itertools.product(*(keys[k] for k in ("lambda", "g", "error"))))
    return [LINK]
