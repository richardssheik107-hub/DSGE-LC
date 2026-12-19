"""Numerical Bayes upper confidence bound after revealing 124 of 140 signs."""
import argparse
from math import log, sqrt
from pathlib import Path

import numpy as np
from scipy.special import expit

from . import info_test as main
from .record import (HERE, check_hashes, fingerprints, finish, private_directory, read, require)

SPEC = HERE / "info_test_oracle_scope.json"
PLAN = read(SPEC)
FILES = [*main.FILES, Path(__file__).resolve(), SPEC]


def experiment(ex):
    fs, solo = main.fs, main.solo
    bank, meta = solo.kernels.load_bank(Path(ex) / "08_参数恢复/线性载荷")
    require(solo.recovery.verify()["bank"] == meta and PLAN["sigma"] == fs.BASE[1], "Design")
    left, right = PLAN["left"], PLAN["right"]
    require(main.separation("rho", left, right) == "continuous", "Overlapping hit sets")
    key = solo.point("rho", right)
    bank[key], _ = solo.kernels.solve_one(key)
    a, b = (fs.observed(fs.raw_load(bank[solo.point("rho", x)])) for x in [left, right])
    noise = a[:, fs.SHOCKS:]
    require(np.array_equal(noise, b[:, fs.SHOCKS:]), "Noise changes between hypotheses")
    chol = np.linalg.cholesky(noise @ noise.T)
    matrices = np.stack([np.linalg.solve(chol, x[:, :fs.SHOCKS]) for x in (a, b)])
    cols = np.arange(1, fs.SHOCKS, 4)
    power = np.sum((matrices[0] - matrices[1]) ** 2, axis=0)
    rank = power / (1 + np.sum(matrices ** 2, axis=1).mean(axis=0))
    hidden = cols[np.argsort(-rank[cols], kind="stable")[:PLAN["hidden"]]]
    known = np.setdiff1d(np.arange(fs.SHOCKS), hidden)
    return matrices, hidden, known


def signs(k):
    return (2.0 * ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1) - 1.0)


class ExactMixture:
    """Split bits into two groups. Cross products retain all dependencies between hidden signs."""
    def __init__(self, matrix):
        x, y = np.array_split(matrix, 2, axis=1)
        self.a = signs(x.shape[1]) @ x.T
        self.b = signs(y.shape[1]) @ y.T
        self.offset = (-0.5 * np.sum(self.a ** 2, axis=1)[:, None]
                       - 0.5 * np.sum(self.b ** 2, axis=1)[None, :] - self.a @ self.b.T)

    def logdensity(self, residual):
        # Constants common to the two equal-size mixtures cancel in Bayes odds.
        p, q = residual @ self.a.T, residual @ self.b.T
        logits = p[:, :, None] + q[:, None, :]
        logits += self.offset
        peak = logits.max(axis=(1, 2))
        logits -= peak[:, None, None]
        np.exp(logits, out=logits)
        return np.log(logits.sum(axis=(1, 2))) + peak - 0.5 * (residual ** 2).sum(axis=1)


def run(ex):
    hashes = fingerprints(FILES)
    H, hidden, known = experiment(ex)
    mixtures = [ExactMixture(m[:, hidden]) for m in H]
    batch = PLAN["batch"]
    n = PLAN["per_seed"]
    require(n % batch == 0, "Batch size")
    results = []
    for seed in PLAN["seeds"]:
        gen = np.random.default_rng(seed)
        state = gen.integers(2, size=n)
        inputs = gen.choice([-1., 1.], size=(n, H.shape[2]))
        noise = gen.standard_normal((n, H.shape[1]))
        obs = noise.copy()
        for j in range(2):
            obs[state == j] += inputs[state == j] @ H[j].T
        scores = []
        for m, rule in zip(H, mixtures, strict=True):
            residual = obs - inputs[:, known] @ m[:, known].T
            scores.append(np.concatenate([rule.logdensity(chunk) for chunk in np.split(residual, n // batch)]))
        delta = scores[1] - scores[0]
        require(np.isfinite(delta).all(), "Mixture odds")
        post = expit(abs(delta))
        for i in range(n):
            results.append(dict(seed=seed, i=i, truth=int(state[i]), log_odds=float(delta[i]),
                                max_posterior=float(post[i]), correct=int((delta[i] > 0) == state[i])))
    sample = np.array([r["max_posterior"] for r in results])
    radius = sqrt(log(1 / PLAN["alpha"]) / (8 * len(sample)))
    require(hashes == fingerprints(FILES), "Source changes")
    return dict(
        sha256_lf=hashes, plan=PLAN, hidden_months_zero_based=sorted(int(i // 4) for i in hidden),
        d2=float(np.sum((H[0] - H[1]) ** 2)), n=len(sample),
        mean=float(sample.mean()), mc_se=float(sample.std(ddof=1) / sqrt(len(sample))),
        upper=float(sample.mean() + radius), radius=radius,
        empirical_accuracy=sum(x["correct"] for x in results) / len(sample),
    ), {"oracle.csv": results}


def verify():
    receipt = main.verify()
    r = receipt["oracle"]
    check_hashes(r, FILES)
    target = next(z for z in receipt["certificates"] if z["target"] == "rho" and z["panel"] == "original"
                  and z["left"] == PLAN["left"] and z["right"] == PLAN["right"])
    require(abs(target["d2"] - r["d2"]) < 1e-10, "Oracle distance")
    require(r["plan"] == PLAN and r["n"] == PLAN["per_seed"] * len(PLAN["seeds"])
            and len(set(r["hidden_months_zero_based"])) == PLAN["hidden"], "Oracle design")
    require(abs(r["upper"] - r["mean"] - sqrt(log(1 / PLAN["alpha"]) / (8 * r["n"]))) < 1e-12, "Bound")
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ex", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    require(bool(args.ex) == bool(args.out), "Supply both paths")
    if args.ex:
        result, tables = run(args.ex)
        finish(private_directory(args.out), result, tables)
        if main.REF.exists():
            require(result == verify(), "Receipt changed")
    else:
        result = verify()
    print(result["n"], result["mean"], result["upper"])
