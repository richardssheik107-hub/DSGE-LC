"""Out-of-target moments and absolute stock use after relaxing information independence.

This increases the set of measured restrictions. A new optimum is computed in
each cell, including at the actual sample price scale, not a replay of a fitted mix.
"""
import argparse
from pathlib import Path

import numpy as np

from . import feed_link as link, feed_scale as scale
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory, read, require,
                     write_json)

st, ff, fr, qa = link.st, link.ff, link.fr, link.qa
FILES = list(dict.fromkeys([*link.FILES, link.OUT, *scale.FILES, scale.OUT, Path(__file__).resolve()]))
OUT = VERIFY / "lc_evidence_feed_levels_20261223.json"
EXTRAS = dict(lead=[qa.FB], dispersion=[qa.S, qa.B], expanded=[qa.FB, qa.F, qa.S, qa.B], inventory=[])
PLAN = dict(base=link.PLAN, mode="both", extra=EXTRAS, cap="free", tol=4.e-7,
            note="Extra moments join the original six. Inventory adds instead an upper bound on "
                 "linear free-stock variance at observed price volatility; excess is charged in "
                 "units of squared steady inventory. No exchange position restriction.")


def inventory_forms(key, w, saved, physical, native):
    hi = qa.PERIODS[w][1]
    inv = np.array(saved["responses"])[:, :hi, fr.POINTS.index("inv")]
    parts = np.stack([np.vstack([native[:2, :hi], y]) for y in inv])
    M = parts @ parts.transpose(0, 2, 1)
    vec = np.array(physical["terms"]["rms"])
    close(abs(np.diagonal(M, axis1=1, axis2=2)[:, 2] - vec[83:]).max(), 0., 1.e-10)
    close(abs(M[0].diagonal()[:2] - vec[:2]).max(), 0., 1.e-10)
    return vec, M


def native_impulses(key):
    a = fr.fa.Access(*fr.CASES[key])
    shock = np.eye(a.m.ns, 2) * (np.asarray(a.m.p.shock_scales[:2]) / a.m.scale[:2])
    width = a.m.ns + a.m.npositive
    coeff = a.J["obs"][fr.fa.LABELS.index("inv"), :width]
    seq = []
    for _ in range(69):
        seq.append(coeff @ np.vstack([shock, a.G @ shock]))
        shock = a.T @ shock
    return np.stack(seq, axis=1)


def program(g, G, target, key, price_var, inventory):
    g, G = np.asarray(g), np.asarray(G)
    cols = link.PLAN["objective"] + EXTRAS[key]
    norm = np.sqrt(target[qa.Q])
    norms = {i: target[i] for i in (qa.Q, qa.R, qa.S, qa.B, qa.F)}
    norms.update({qa.PQ: norm, qa.PS: np.sqrt(target[qa.S]), qa.PB: np.sqrt(target[qa.B]),
                  qa.QS: norm*np.sqrt(target[qa.S]), qa.FB: np.sqrt(target[qa.F]*target[qa.B])})
    sc = np.array([norms[i] for i in cols])
    W = np.linalg.inv(np.linalg.cholesky(G[:, 0]).swapaxes(-1, -2))[:, None]
    left = W.swapaxes(-1, -2)
    b = (g[:, cols] / g[:, :1] - target[cols]) / sc
    raw = G[:, cols] - G[:, :1]*target[None, cols, None, None]
    corr = (left @ raw @ W) / sc[None, :, None, None]
    c, A, rhs, E, d = ff.assembled(b.T, np.zeros((3, len(g))), np.ones(len(g)), None)
    forms = np.concatenate([corr, -corr], axis=1)
    if key == "inventory":
        vec, M = inventory
        constraint = price_var * vec / g[:, 0] - 1.
        A = np.vstack([A, np.r_[constraint, -1.]])
        rhs = np.r_[rhs, 0.]
        stock = left @ (price_var * M[:, None] - G[:, :1]) @ W
        forms = np.concatenate([forms, stock], axis=1)
    return c, A, rhs, E, d, forms


def certify(prog, rec=None):
    sol = link.solve(prog, rec)
    # Recheck weak duality normalizing ALL soft rows including the new ones.
    y = np.maximum(-np.array(sol["solution"]["u"]), 0.)
    y /= max(1., y.sum())
    omitted = np.linalg.eigvalsh(np.einsum("bqij,q->bij", prog[-1], y)).min()
    lo = max(0., float(min((y @ prog[1][:, :-1]).min(), omitted)))
    require(sol["solution"]["value"] - lo <= PLAN["tol"], "Level envelope")
    if rec is None:
        sol["verified_lower"] = lo
    close(lo, sol["verified_lower"], 1.e-9)
    return sol


def compute(v, new):
    check_hashes(v, FILES)
    ref, options, stock_scale = read(link.OUT), read(st.OUT), read(scale.OUT)
    for mod, archive in [(link, ref), (st, options), (scale, stock_scale)]:
        check_hashes(archive, mod.FILES)
    data, src, _ = ff.sources()
    require(v["plan"] == PLAN, "Level design")
    summary = []
    for key in fr.CASES:
        if new:
            v["cases"][key] = dict(native=native_impulses(key).tolist(), windows={})
        row = v["cases"][key]
        native = np.array(row["native"])
        require(native.shape == (2, 69), "Native free stock")
        for w in qa.PERIODS:
            g, _ = scale.data(key, w, options, data, src)
            release = ref["cases"][key]["windows"][w]
            inventory = inventory_forms(key, w, options["cases"][key],
                                        stock_scale["cases"][key]["windows"][w], native)
            if new:
                row["windows"][w] = {}
            for source in qa.SOURCES:
                if new:
                    row["windows"][w][source] = {}
                group = row["windows"][w][source]
                old = release["results"][source+"/free"]["both"]["lower"]
                target = np.array(data["sessions"][w][source][-1])
                for k in EXTRAS:
                    prob = program(g, release["forms"], target, k, stock_scale["price_variance"][w], inventory)
                    if new:
                        group[k] = certify(prob)
                    else:
                        certify(prob, group[k])
                    r = group[k]
                    require(r["solution"]["value"] >= old - PLAN["tol"], "Nested screen")
                    summary.append(dict(design=key, w=w, survey=source, check=k, lower=r["verified_lower"],
                                        upper=r["solution"]["value"]))
                for k in ("lead", "dispersion"):
                    require(group["expanded"]["solution"]["value"] >= group[k]["verified_lower"]-PLAN["tol"],
                            "Expanded screen")
        if new:
            print(key, summary[-1]["upper"], flush=True)
    require(list(v["cases"]) == list(fr.CASES), "Cases")
    return summary


def validate(v):
    compute(v, False)
    return v


def run(out):
    private_directory(out)
    v = dict(plan=PLAN, sha256_lf=fingerprints(FILES), cases={})
    summary = compute(v, True)
    return finish(out, validate(v), {"expanded.csv": summary})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    v = run(args.out)
    if args.publish:
        write_json(OUT, v)
