"""Two overlapping windows under the martingale-error null, in simple returns.

If feasible, an explicit adapted signed construction reproduces the six expected
centered moments. No structural equilibrium or recovered shock sequence is implied.
"""
import argparse
from pathlib import Path

import numpy as np

from . import feed_predictable as pr
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory, read, require,
                     write_json)

ff = pr.ce.ff
OUT = VERIFY / "lc_evidence_feed_nested_20261223.json"
FILES = [*pr.FILES, pr.OUT, Path(__file__).resolve()]
PLAN = dict(prefix=11, n=15, targets=["bb", "be", "ee"],
            scope="Simple returns, shared start, nested information. Expected centered products. "
                  "A predictable component in the pricing error is not covered.")


def targets():
    v = read(pr.OUT)
    check_hashes(v, pr.FILES)
    return {k[6:]: (r, v["evidence"]["extended"+k[5:]]) for k, r in v["evidence"].items()
            if k.startswith("short/")}


def quantities(s, z):
    m, n = PLAN["prefix"], PLAN["n"]
    T, G, V = np.diff([[0., 0., 0.], [(m-1)*s["bb"], -(m-1)*s["be"], m*s["ee"]],
                      [(n-1)*z["bb"], -(n-1)*z["be"], n*z["ee"]]], axis=0).T
    require(min(*T, *V) > 0., "Block power")
    i = np.arange(1, n+1)
    J = np.vstack([np.maximum(1/i-1/m, 0.), 1/np.maximum(i, m)-1/n])
    upper = np.array([V[0]*J[0, 0], V[0]*J[1, 0] + V[1]*J[1, m]])
    return T, G, V, J, upper


def problem(s, z):
    """Variance divided by its minimum. Minimize largest normalized variance."""
    T, G, V, J, _ = quantities(s, z)
    m, n = PLAN["prefix"], PLAN["n"]
    early = np.r_[np.ones(m), np.zeros(n-m)]
    A = np.vstack([np.c_[-np.eye(n), np.zeros(n)], np.c_[np.eye(n), -np.ones(n)],
                   np.c_[np.outer(G**2 / (T*V[0]), early) - J, np.zeros(2)]])
    b = np.r_[-np.ones(n), np.zeros(n+2)]
    E = np.r_[early*V[1]/V[0] - (1.-early), 0.][None]
    return np.r_[np.zeros(n), 1.], A, b, E, np.zeros(1)


def witness(s, z, u):
    m, n = PLAN["prefix"], PLAN["n"]
    T, G, V, J, _ = quantities(s, z)
    v = u * (V[0] / u[:m].sum())
    close(v[m:].sum(), V[1], 1.e-10)
    # The first n signs are news. The last two are independent and known before quoting.
    E = np.column_stack([np.diag(np.sqrt(v)), np.zeros((n, 2))])
    B = np.zeros_like(E)
    for j, (a, d) in enumerate([(1, m), (m, n)]):
        energy = J[j] @ v
        for i in range(a, d):
            B[i] = B[:i].mean(0) + G[j]/energy * E[:i].mean(0)
        rest = T[j]-G[j]**2/energy
        require(rest >= -1.e-10, "Prediction energy")
        B[d-1, n+j] = np.sqrt(max(0., rest)*d/(d-1))
    require(not np.triu(B[:, :n]).any(), "No look ahead")
    for length, ref in ((m, s), (n, z)):
        h = np.eye(length) - 1./length
        q, e = (h@u[:length] for u in (B, E))
        for k, x, y in [("bb", q, q), ("be", q, e), ("ee", e, e)]:
            close(float(np.sum(x*y)/(length-1)), ref[k], 1.e-10)
    require(abs(B+E).sum(1).max() < 1. and abs(B).sum(1).max() < 1., "Gross price on signed support")
    return B, E


def compute(s, z, saved=None):
    T, G, V, J, upper = quantities(s, z)
    rec = dict(T=T.tolist(), G=G.tolist(), V=V.tolist(), required=(G**2/T).tolist(),
               ceiling=upper.tolist(), ratio=(abs(G)/np.sqrt(T*upper)).tolist(),
               feasible=bool(np.all(G**2 <= T*upper)), certificate=None)
    if rec["feasible"]:
        prob = problem(s, z)
        sol = ff.result(*prob) if saved is None else saved["certificate"]
        x, _ = ff.assess(sol, *prob)
        B, E = witness(s, z, x[:-1])
        close(x[:-1].max()/x[:-1].min(), sol["value"])
        rec["certificate"] = sol
    return rec


def validate(v):
    check_hashes(v, FILES)
    obs = targets()
    require(v["plan"] == PLAN and list(v["tests"]) == list(obs) and len(obs) == 16, "Scope")
    for k, pair in obs.items():
        old = v["tests"][k]
        fresh = compute(*pair, old)
        require(fresh["feasible"] == old["feasible"] and fresh["certificate"] == old["certificate"], "Test")
        for field in ("T", "G", "V", "required", "ceiling", "ratio"):
            close(abs(np.array(fresh[field])-old[field]).max(), 0., 1.e-11)
    return v


def run(out):
    private_directory(out)
    tests = {k: compute(*pair) for k, pair in targets().items()}
    log = [dict(key=k, ok=z["feasible"], second_ratio=z["ratio"][1],
                min_factor=z["certificate"]["value"] if z["feasible"] else None) for k, z in tests.items()]
    return finish(out, validate(dict(sha256_lf=fingerprints(FILES), plan=PLAN, tests=tests)),
                  {"witness.csv": log})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--publish", action="store_true")
    q = cli.parse_args()
    v = run(q.out)
    if q.publish:
        write_json(OUT, v)
