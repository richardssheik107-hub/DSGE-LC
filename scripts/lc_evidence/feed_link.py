"""Correlated demand, input cost and advance-production signals, one timing per news.

A pricing-oracle eigenproblem checks *all* real signed combinations in each
subspace. No grid of correlations and no choice of weights from actual paths.
"""
import argparse
from pathlib import Path

import numpy as np

from . import feed_staging as st
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory, read, require,
                     write_json)

ff, fr, qa = st.ff, st.fr, st.qa
OUT = VERIFY / "lc_evidence_feed_link_20261223.json"
FILES = [*st.FILES, st.OUT, Path(__file__).resolve()]
BLOCKS = {"demand": [0, 2], "cost": [1, 2], "both": [0, 1, 2]}
PLAN = dict(blocks=BLOCKS, scenarios=[list(x) for x in st.SC], dates=qa.PERIODS, objective=ff.SETS["joint"],
            surveys=qa.SOURCES, tol=3.e-7, limit=120, caps=["free", "median"],
            meaning="One release may convey demand, material cost and a change in a single preparation "
                    "schedule. All within-release covariances allowed, other columns independent. "
                    "Necessary leading-order test. Each survey and restriction optimized separately.")


def cross(a, key, rec, stock, src):
    """Polarize expected products and the leading-order portfolio numerators."""
    z, y = fr.solve(a, fr.derivatives(a), fr.forcing())
    _, zs, ys = st.solve(a)
    gap = abs(ys[:, :, fr.KEEP].transpose(1, 0, 2) - rec["responses"]).max()
    close(gap, 0., 1.e-10)
    n = len(st.SC)
    # Each of 16 groups contains the 2 native directions and 1 dated amendment.
    # Append the pair sums for polarizing; the first four columns stay native.
    def extend(x, u):
        return np.concatenate([x[:, :4], u, x[:, :1] + x[:, 1:2], x[:, :1] + u, x[:, 1:2] + u], axis=1)
    vx, vy = extend(z, zs), extend(y, ys)
    r, H = ff.terms(a, vx, vy)
    finance = np.column_stack([H.T, r])
    def build(v):
        require(len(v) == 3 + n + 1 + n * 2, "Columns")
        pieces = []
        for j in range(n):
            d = np.zeros((v.shape[1], 3, 3))
            dd = v[[0, 1, 3 + j]]
            d[:, np.arange(3), np.arange(3)] = dd.T
            for k, l, ix in [(0, 1, 3+n), (0, 2, 4+n+j), (1, 2, 4+2*n+j)]:
                d[:, k, l] = d[:, l, k] = (v[ix] - dd[k] - dd[l]) / 2.
            pieces.append(d)
        return np.stack(pieces)
    win = {}
    for w, dates in qa.PERIODS.items():
        v = fr.am.moments(np.delete(vy[:, :, :13], 3, axis=1).transpose(0, 2, 1), dates)
        g, _ = ff.prepare(w, key, stock, src)
        close(abs(g[:3] - v[:3]).max(), 0., 1.e-10)
        close(abs(np.array(rec["windows"][w]["moments"]) - v[3:3+n]).max(), 0., 1.e-10)
        win[w] = build(v)
    return win, build(finance)


def pricing(G, F, t, cols, cap):
    """Whiten each 2x2/3x3 price form and express every LP inequality in the same units."""
    def subset(x):
        return np.asarray(x)[:, :, cols][:, :, :, cols]
    g, f = subset(G), subset(F)
    val = np.linalg.eigvalsh(g[:, 0])
    require(np.min(val / val[:, -1:]) > 1.e-10, "Price rank")
    # Positive Cholesky diagonal makes saved coordinates invariant to eigenvector sign choices.
    T = np.linalg.inv(np.linalg.cholesky(g[:, 0]).swapaxes(-1, -2))
    def white(x):
        return T[:, None].swapaxes(-1, -2) @ x @ T[:, None]
    q, h = white(g), white(f)
    close(abs(q[:, 0] - np.eye(len(cols))).max(), 0., 1.e-9)
    scale = np.sqrt(t[qa.Q])
    norms = np.array([t[qa.Q], scale, t[qa.R], np.sqrt(t[qa.S]), np.sqrt(t[qa.B]), scale*np.sqrt(t[qa.S])])
    ix = PLAN["objective"]
    C = (q[:, ix] - q[:, :1] * t[None, ix, None, None]) / norms[None, :, None, None]
    constraints = [C, -C]
    if cap is not None:
        constraints += [h[:, :3] - cap*h[:, 3:], -h[:, :3] - cap*h[:, 3:]]
    A = np.concatenate(constraints, axis=1)
    close(abs(A - A.swapaxes(-1, -2)).max(), 0., 1.e-9)
    return A


def program(G, F, g, target, C, v, cols, cap):
    forms = pricing(G, F, target, cols, cap)
    eq = ff.rows(g, target, PLAN["objective"])
    c, A, b, E, d = ff.assembled(eq, C, v, cap)
    return c, A, b, E, d, forms


def solve(prog, ref=None):
    c, A, b, E, d, forms = prog
    directions, atoms = [], []
    def append(block, row):
        vec = np.asarray(row)
        close(vec @ vec, 1., 1.e-10)
        require(0 <= block < len(st.SC), "Group")
        directions.append([int(block), vec.tolist()])
        atoms.append(vec @ forms[block] @ vec)
    if ref is not None:
        for group, row in ref["active"]:
            append(group, row)
    for step in range(PLAN["limit"]):
        n = len(atoms)
        prob = (np.r_[c[:-1], np.zeros(n), 1.], np.column_stack([A[:, :-1], *atoms, A[:, -1]]), b,
                np.r_[E[0, :-1], np.ones(n), 0.][None], d)
        sol = ff.result(*prob) if ref is None else ref["solution"]
        x, _ = ff.assess(sol, *prob)
        # Dual u<=0, w free. w <= -u' column for *every* omitted response.
        mass = np.maximum(0., -np.asarray(sol["u"]))
        mass /= max(1., mass[:2*len(PLAN["objective"])].sum())
        dual = np.einsum("gkij,k->gij", forms, mass)
        eig, vec = np.linalg.eigh(dual)
        lower = max(0., min(float(eig.min()), float(np.min(mass @ A[:, :-1]))))
        if ref is not None:
            close(ref["lower"], lower, 1.e-9)
            require(sol["value"] - lower <= PLAN["tol"], "Unverified prices")
            return ref
        if sol["value"] - lower <= PLAN["tol"]:
            # Keep primal-positive columns only; re-index the sparse witness.
            ids = np.flatnonzero(x[len(c)-1:-1])
            sol["x"] = ff.sparse(np.r_[x[:len(c)-1], x[len(c)-1+ids], x[-1]])
            obj = dict(active=[directions[i] for i in ids], solution=sol, lower=lower, steps=step+1)
            return solve(prog, obj)
        for k in np.flatnonzero(eig[:, 0] < sol["w"][0] - 1.e-8):
            append(k, vec[k, :, 0])
    raise ValueError("Direction iteration limit")


def case(key, st_ref, front, source, stock, limits, ref=None):
    saved = st_ref["cases"][key]
    if ref is None:
        a = fr.fa.Access(*fr.CASES[key])
        Y, W = cross(a, key, saved, stock, source)
        rec = dict(price_load=W.tolist(), windows={})
    else:
        rec = ref
    orig = front["cases"][key]
    combined = dict(H=np.column_stack([orig["H"], saved["H"]]), r=orig["r"] + saved["r"])
    for w in qa.PERIODS:
        earlier = saved["windows"][w]
        g0, _ = ff.prepare(w, key, stock, source)
        g = np.vstack([g0, earlier["moments"]])
        C, v = ff.compile_window(combined, g)
        if ref is None:
            rec["windows"][w] = dict(forms=Y[w].tolist(), results={})
        result = rec["windows"][w]
        for source_id in PLAN["surveys"]:
            target = np.array(stock["sessions"][w][source_id][-1])
            parent = earlier["bounds"]["joint" if source_id == "common_last" else "monthly_joint"]
            for cap in PLAN["caps"]:
                tag = source_id + "/" + cap
                if ref is None:
                    result["results"][tag] = {}
                solutions = result["results"][tag]
                for mode, cols in BLOCKS.items():
                    p = program(result["forms"], rec["price_load"], g, target, C, v, cols, limits[cap])
                    if ref is None:
                        solutions[mode] = solve(p)
                    else:
                        solve(p, solutions[mode])
                    require(solutions[mode]["lower"] <= parent[cap]["value"]+1.e-8, "Nested controls")
                require(solutions["both"]["lower"] <= min(solutions[m]["solution"]["value"]
                        for m in ("demand", "cost")) + 1.e-8, "Nested information")
    return rec


def run(out):
    private_directory(out)
    st_ref, front = read(st.OUT), read(ff.OUT)
    stock, source, limits = ff.sources()
    check_hashes(st_ref, st.FILES)
    check_hashes(front, ff.FILES)
    v = dict(plan=PLAN, sha256_lf=fingerprints(FILES), cases={})
    details = []
    for key in fr.CASES:
        item = v["cases"][key] = case(key, st_ref, front, source, stock, limits)
        for w, data in item["windows"].items():
            for tag, modes in data["results"].items():
                for mode, r in modes.items():
                    details.append(dict(key=key, window=w, source=tag, mode=mode,
                                        lower=r["lower"], upper=r["solution"]["value"], iterations=r["steps"]))
        print(key, details[-1]["upper"], flush=True)
    return finish(out, validate(v), {"bounds.csv": details})


def validate(v):
    check_hashes(v, FILES)
    st_ref, front = read(st.OUT), read(ff.OUT)
    check_hashes(st_ref, st.FILES)
    check_hashes(front, ff.FILES)
    stock, source, limits = ff.sources()
    require(v["plan"] == PLAN and list(v["cases"]) == list(fr.CASES), "Scope")
    for key, rec in v["cases"].items():
        case(key, st_ref, front, source, stock, limits, rec)
    return v


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--publish", action="store_true")
    q = p.parse_args()
    v = run(q.out)
    if q.publish:
        write_json(OUT, v)
