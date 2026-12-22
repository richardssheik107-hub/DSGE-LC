"""How much can demeaning alone move the expected futures forecast covariance?

The population object is a ratio of expected within-window cross-products,
never a bound for an observed path. Contrast it with actual paired histories.
"""
import argparse
from pathlib import Path

import numpy as np

from . import feed_levels as lev, feed_stream_read as stream
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory, read,
                     require, rows, write_json)

ff, qa = lev.ff, lev.qa
FILES = list(dict.fromkeys([*lev.FILES, lev.OUT, *stream.FILES, stream.OUT, Path(__file__).resolve()]))
OUT = VERIFY / "lc_evidence_feed_centering_20261223.json"
PLAN = dict(calendars=qa.PERIODS, surveys=qa.SOURCES, quote=10, groups=stream.PLAN["run"]["rules"],
            measure="Minus correlation of log basis and next real return less log basis. "
                    "Use expected centered products for the bound; single paths may exceed it.")


def bound(n, include_first):
    require(n >= 2, "Short window")
    d = np.arange(n-1, 0, -1, dtype=float)
    A = np.diag(d) - np.minimum.outer(d, d) / n
    if include_first:
        A += np.eye(n-1) - np.ones_like(A) / (n-1)
    require(np.linalg.eigvalsh(A).min() > 0., "Positive metric")
    return float(np.sqrt((d @ np.linalg.solve(A, d)) / (n*n*(n-1))))


def ratio(bb, fb, ff_):
    ee = ff_ + bb - 2 * fb
    require(np.min(bb) > 0 and np.min(ee) > 0, "Nondegenerate basis and return error")
    return (bb - fb) / np.sqrt(bb * ee)


def measure(b, f):
    b = b - b.mean(axis=-1, keepdims=True)
    e = f - f.mean(axis=-1, keepdims=True) - b
    den = np.linalg.norm(b, axis=-1) * np.linalg.norm(e, axis=-1)
    require(np.min(den) > 0., "Nonconstant history")
    return -(b * e).sum(-1) / den


def market(base, stock):
    bridge = qa.bridge
    p, b, _ = bridge.load(base, base/"排产时点_20261220/库存口径/正式", bridge.tp.validate(read(bridge.tp.OUT)))
    result = {}
    for w, (lo, hi) in qa.PERIODS.items():
        n = hi-lo
        target = np.array(stock["sessions"][w]["common_last"])
        stats = ratio(target[:, qa.B], target[:, qa.FB], target[:, qa.F])
        spread = b[5:5+n, :].T
        lead = np.diff(p[6:7+n, :], axis=0).T
        close(abs(measure(spread, lead) - stats).max(), 0., 1.e-10)
        drop = np.array([measure(np.delete(spread[-1], j), np.delete(lead[-1], j)) for j in range(n)])
        result[w] = dict(n=n, bound=bound(n, False), anchor_bound=bound(n, True),
                         slots=stats.tolist(), tenth=float(stats[-1]), leave_one_min=float(drop.min()),
                         leave_one_max=float(drop.max()), smallest_on_removal=int(drop.argmin())+1,
                         largest_on_removal=int(drop.argmax())+1)
    return result


def theoretical(stock, staged, linked):
    """Audit for every independent column and all simultaneous news directions."""
    out = {}
    for w, (lo, hi) in qa.PERIODS.items():
        extrema = []
        for key in lev.fr.CASES:
            g0 = np.array(stock["cases"][key]["windows"][w]["moments"])
            g = np.vstack([g0, staged["cases"][key]["windows"][w]["moments"]])
            bb, fb, f = g[:, [qa.B, qa.FB, qa.F]].T
            extrema.append(float(abs(ratio(bb, fb, f)).max()))
            blocks = np.array(linked["cases"][key]["windows"][w]["forms"])
            B, H, F = (blocks[:, i] for i in (qa.B, qa.FB, qa.F))
            E = F + B - 2*H
            # The norm bound for all vectors x implies the PSD matrix
            # t B + E/t +/- 2(B-H)/bound for any t>0. Probe several scales.
            for t in (.1, 1., 10.):
                for sign in (1., -1.):
                    test = t*B + E/t + sign*2*(B-H)/bound(hi-lo, True)
                    require(np.linalg.eigvalsh(test).min() > -1.e-12, "Quadratic necessary condition")
        require(max(extrema) < bound(hi-lo, True) + 1.e-10, "Theoretical envelope")
        out[w] = max(extrema)
    return out


def actual(root, key, group, info):
    folder = root/"成组反号"/key
    require(group["passed"] and digest(folder/"audit.json") == group["archive"], "Complete archive")
    raw = rows(folder/"rows.csv", group["local"]["rows.csv"])
    grid = sorted(raw, key=lambda r:(r["tag"], int(r["path"]), int(r["t"])))
    ordered = [(tag, i, j, k) for tag, tape in stream.fs.tapes() for i, row in enumerate(tape)
               for j, k in enumerate(row)]
    require(len(grid) == 128*69 and all((r["tag"], int(r["path"]), int(r["t"]), int(r["sign"])) == x
                                       for r, x in zip(grid, ordered, strict=True)), "All paths")
    p, h = (np.log([float(r[k]) for r in grid]).reshape(128, 69) for k in ("spot", "forward"))
    output, trace = {}, []
    for w, (lo, hi) in qa.PERIODS.items():
        b = h[:, lo:hi] - p[:, lo:hi]
        f = p[:, lo+1:hi+1] - p[:, lo:hi]
        z = measure(b, f)
        bb, ff_ = (x-x.mean(1, keepdims=True) for x in (b, f))
        po = ratio((bb*bb).sum(), (bb*ff_).sum(), (ff_*ff_).sum())
        thresh = info[w]["tenth"]
        output[w] = dict(n=len(z), pooled=float(po), beyond=int((abs(z) > info[w]["bound"]).sum()),
                         at_least_observed=int((z >= thresh).sum()),
                         parent_groups=int((z.reshape(16, 8) >= thresh).any(1).sum()),
                         median=float(np.median(z)), low=float(z.min()), high=float(z.max()))
        trace.extend(dict(key=key, window=w, index=i, parent=i//8, result=float(val))
                     for i, val in enumerate(z))
    return output, trace


def validate(v):
    check_hashes(v, FILES)
    st, linked, records = read(lev.st.OUT), read(lev.link.OUT), read(stream.OUT)
    for mod, val in [(lev.st, st), (lev.link, linked), (stream, records)]:
        check_hashes(val, mod.FILES)
    stock, src, _ = ff.sources()
    require(v["plan"] == PLAN and list(v["cases"]) == list(PLAN["groups"]), "Coverage")
    theory = theoretical(src, st, linked)
    for w, (lo, hi) in qa.PERIODS.items():
        d = v["data"][w]
        target = np.array(stock["sessions"][w]["common_last"])
        close(d["bound"], bound(hi-lo, False))
        close(d["anchor_bound"], bound(hi-lo, True))
        close(abs(np.array(d["slots"]) - ratio(target[:, qa.B], target[:, qa.FB], target[:, qa.F])).max(), 0.)
        close(d["slots"][-1], d["tenth"])
        close(theory[w], v["columns"][w])
        for key, entry in v["cases"].items():
            x = entry[w]
            require(records["cases"][key]["passed"] and x["n"] == 128 and
                    x["parent_groups"] <= x["at_least_observed"] <= 8*x["parent_groups"] <= 128 and
                    0 <= x["beyond"] <= 128 and -1. <= x["low"] <= x["median"] <= x["high"] <= 1., "Counts")
    return v


def run(base, root, out):
    private_directory(out)
    stock, src, _ = ff.sources()
    data = market(base, stock)
    summary = theoretical(src, read(lev.st.OUT), read(lev.link.OUT))
    obj = dict(plan=PLAN, sha256_lf=fingerprints(FILES), data=data, columns=summary, cases={})
    trace = []
    for key, group in read(stream.OUT)["cases"].items():
        obj["cases"][key], rows_ = actual(root, key, group, data)
        trace.extend(rows_)
    return finish(out, validate(obj), {"histories.csv": trace})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("root", "base", "out"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    v = run(args.base, args.root, args.out)
    if args.publish:
        write_json(OUT, v)
