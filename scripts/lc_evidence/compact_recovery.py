"""Two-parameter synthetic recovery for the compact benchmark.

The trainer never sees the realized signs of the evaluation histories.
The deviation observation is a linear approximation to log changes.
"""

import argparse
import json
from dataclasses import replace

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import least_squares

from .compact_market import SIGNS, Policy, Specification


def obs(p, mode):
    q, i, price, _ = p.U
    basis = p.F[0] - price
    eye = np.eye(7)
    inst = np.stack((price, q, i, basis))
    lag = np.zeros_like(inst)
    if mode == "delta":
        inst[2] /= p.s.target
        lag[:3] = -inst[:3]
        inst[3] = p.F[0] / p.constant[0] - price
    if mode in ("plan", "bulletin"):
        inst = np.vstack([inst, eye[2]])
        lag = np.vstack([lag, np.zeros(7)])
    return inst, lag


def triangle(m):
    n = m.shape[-1]
    a, b = np.tril_indices(n)
    return np.concatenate(
        [m[..., 0, a, b], m[..., 1:, :, :].reshape(*m.shape[:-3], -1)], axis=-1
    )


def theory(p, mode):
    now, old = obs(p, mode)
    V = solve_discrete_lyapunov(p.M, p.W @ p.W.T)
    T = now @ p.M + old
    lead = T @ (V @ now.T + p.M @ V @ old.T)
    return triangle(
        np.stack(
            [
                T @ V @ T.T + now @ p.W @ p.W.T @ now.T,
                lead,
                T @ p.M @ (V @ now.T + p.M @ V @ old.T),
            ]
        )
    )


def draw(p, N, L, seed):
    size = L + (L == 22)
    rng = np.random.default_rng(seed)
    x = np.zeros((N, 7))
    for _ in range(120):
        x = p.step(x, SIGNS[rng.integers(0, 16, N)])
    out = np.empty((N, size + 1, 7))
    out[:, 0] = x
    for k in range(size):
        x = p.step(x, SIGNS[rng.integers(0, 16, N)])
        out[:, k + 1] = x
    return out, rng.standard_normal((N, size, 5))


def moments(p, mode, base, noise, sd):
    inst, lag = obs(p, mode)
    y = base[:, 1:] @ inst.T + base[:, :-1] @ lag.T
    scale = np.full(y.shape[-1], sd, dtype=float)
    if mode == "bulletin":
        scale[-1] = 0.05
    y += noise[:, :, : y.shape[-1]] * scale
    sel = np.ones(y.shape[1], bool)
    if y.shape[1] == 23:
        sel[8] = False
    mats = []
    for h in [0, 1, 2]:
        t = np.arange(h, len(sel))
        ids = t[sel[t] & sel[t - h]]
        mats.append((y[:, ids].transpose(0, 2, 1) @ y[:, ids - h]) / len(ids))
    mats[0] -= np.diag(scale**2)
    return triangle(np.stack(mats, axis=1))


def estimate(s, mode, sample, train, method):
    C = np.cov(train, rowvar=False)
    R = np.linalg.cholesky(C + 0.01 * np.diag(np.diag(C)))
    T = np.linalg.solve(R, np.eye(len(R)))
    target = np.array([s.rho, s.k])
    lo = np.array([0.05, 0.1])
    hi = np.array([0.98, 5.0])

    def f(a):
        return T @ theory(Policy(replace(s, rho=a[0], k=a[1]), method), mode)

    result = []
    start = np.array([0.7, 1.4])
    for j, sim in enumerate(sample):
        try:
            v = T @ sim
            fit = least_squares(
                lambda a, v=v: f(a) - v,
                start,
                bounds=(lo, hi),
                diff_step=1e-5,
                gtol=1e-8,
                xtol=1e-10,
                ftol=1e-10,
                max_nfev=60,
            )
            edge = np.minimum(hi - fit.x, fit.x - lo) < 1e-4
            result.append(
                {
                    "trial": j,
                    "x": fit.x,
                    "cost": fit.cost,
                    "bounds": edge,
                    "status": fit.status,
                    "success": fit.success,
                    "nfev": fit.nfev,
                    "gradient": fit.optimality,
                }
            )
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as e:
            result.append({"trial": j, "error": repr(e), "success": False})
    pars = np.array([r["x"] for r in result if "x" in r])
    stepped = np.array([r["bounds"] for r in result if "x" in r])
    rate = np.abs(pars - target)
    return {
        "rows": result,
        "rmse": np.mean(rate**2, axis=0) ** 0.5,
        "boundaries": stepped.sum(axis=0),
        "edge": np.any(stepped, axis=1).sum(),
        "median": np.median(pars, axis=0),
        "n": len(result),
        "converged": sum(bool(r["success"]) for r in result),
        "sample_norm": float(
            np.linalg.norm(T @ (train.mean(axis=0) - f_inv(s, mode, method)))
        ),
    }


def f_inv(s, mode, method):
    return theory(Policy(replace(s, rho=0.7, k=1.4), method), mode)


def experiment(
    s, length=22, mode="delta", noise=0.01, repetitions=64, method="surplus"
):
    if length not in (22, 240) or mode not in ("delta", "levels", "plan", "bulletin"):
        raise ValueError("unregistered measurement")
    true = Policy(s, method)
    design = Policy(replace(s, rho=0.7, k=1.4), method)
    training = []
    for seed in np.random.SeedSequence([270104, length]).spawn(8):
        batch = draw(design, 512, length, seed)
        training.append(moments(design, mode, *batch, noise))
    test = draw(true, repetitions, length, 270105)
    return estimate(
        s, mode, moments(true, mode, *test, noise), np.vstack(training), method
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--months", type=int, choices=[22, 240], default=22)
    cli.add_argument(
        "--mode", choices=["levels", "delta", "plan", "bulletin"], default="delta"
    )
    cli.add_argument("--noise", type=float, choices=[0, 0.01], default=0.01)
    args = cli.parse_args()
    report = experiment(Specification(), args.months, args.mode, args.noise)
    print(json.dumps(report, default=lambda x: x.tolist(), allow_nan=False, indent=2))
