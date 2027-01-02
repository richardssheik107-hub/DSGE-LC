"""Paired covariance recovery with errors attached to date and delivery month."""

import json
from dataclasses import replace

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import least_squares

from .compact_market import Policy, Specification
from .compact_recovery import draw, triangle


def matrices(n):
    # primitive log levels: p q s F1 F2 F3
    I = np.eye(6)
    P, Q, S, F, H, J = I
    return np.stack((P, Q, S, F - P, F, H))[:n], -np.stack((P, Q, S, P * 0, H, J))[:n]


def obs(p, n):
    a, b = matrices(n)
    c = np.vstack([p.U[2], p.U[0], p.U[1] / p.s.target, p.F / p.constant[:, None]])
    return a @ c, b @ c


def expectation(p, n):
    V = solve_discrete_lyapunov(p.M, p.W @ p.W.T)
    A, B = obs(p, n)
    H = np.column_stack((A, B))
    P = np.block([[V, p.M @ V], [V @ p.M.T, V]])
    M = np.block([[p.M, np.zeros((7, 7))], [np.eye(7), np.zeros((7, 7))]])
    return triangle(
        np.stack([H @ np.linalg.matrix_power(M, i) @ P @ H.T for i in range(3)])
    )


def sample(p, x, noise):
    A, B = obs(p, 6)
    a, b = matrices(6)
    data = x[:, 1:] @ A.T + x[:, :-1] @ B.T + noise[:, 1:] @ a.T + noise[:, :-1] @ b.T
    assert (
        np.max(
            abs(
                data[:, 1:, 4]
                + data[:, :-1, 5]
                - (
                    x[:, 2:] @ (p.F[0] / p.constant[0])
                    - x[:, :-2] @ (p.F[2] / p.constant[2])
                    + noise[:, 2:, 3]
                    - noise[:, :-2, 5]
                )
            )
        )
        < 1e-12
    )
    v = []
    for h, R in enumerate([a @ a.T + b @ b.T, b @ a.T, np.zeros((6, 6))]):
        ind = np.arange(h, 23)
        sel = ind[(ind != 8) & (ind - h != 8)]
        assert len(sel) == [22, 20, 19][h]
        v.append(
            data[:, sel].transpose(0, 2, 1) @ data[:, sel - h] / len(sel) - R * 0.01**2
        )
    return np.stack(v, axis=1)


def estimate(s, n, train, test, solver):
    X = triangle(train[:, :, :n, :n])
    Y = triangle(test[:, :, :n, :n])
    cov = np.cov(X, rowvar=False)
    L = np.linalg.cholesky(cov + 0.01 * np.diag(np.diag(cov)))
    W = np.linalg.inv(L)
    target = np.array([s.rho, s.k])
    lo = np.array([0.05, 0.1])
    hi = np.array([0.98, 5.0])

    def model(th):
        return W @ expectation(Policy(replace(s, rho=th[0], k=th[1]), solver), n)

    outcomes = []
    for j, sim in enumerate(Y):
        v = W @ sim
        result = least_squares(
            lambda t, v=v: model(t) - v,
            [0.7, 1.4],
            bounds=(lo, hi),
            diff_step=1e-5,
            gtol=1e-8,
            xtol=1e-10,
            ftol=1e-10,
            max_nfev=60,
        )
        outcomes.append(
            {
                "id": j,
                "x": result.x,
                "nfev": result.nfev,
                "success": result.success,
                "status": result.status,
                "cost": result.cost,
                "optimality": result.optimality,
            }
        )
    values = np.stack([r["x"] for r in outcomes])
    return {
        "rmse": np.mean((values - target) ** 2, axis=0) ** 0.5,
        "medae": np.median(abs(values - target), axis=0),
        "boundary": (np.minimum(values - lo, hi - values) < 1e-4).any(axis=1).sum(),
        "success": sum(bool(r["success"]) for r in outcomes),
        "rows": outcomes,
    }


def shared_experiment(s, solver="surplus"):
    """Use the same sign histories and quote errors for all three information sets."""
    true = Policy(s, solver)
    design = Policy(replace(s, rho=0.7, k=1.4), solver)
    train = []
    rng = np.random.default_rng(270109)
    for ch in np.random.SeedSequence([270104, 22]).spawn(8):
        x, _ = draw(design, 512, 22, ch)
        train.append(sample(design, x, 0.01 * rng.standard_normal((512, 24, 6))))
    x, _ = draw(true, 64, 22, 270105)
    test = sample(
        true, x, 0.01 * np.random.default_rng(270110).standard_normal((64, 24, 6))
    )
    train = np.vstack(train)
    return {n: estimate(s, n, train, test, solver) for n in (4, 5, 6)}


if __name__ == "__main__":
    print(
        json.dumps(
            shared_experiment(Specification()),
            default=lambda x: x.tolist(),
            allow_nan=False,
            indent=2,
        )
    )
