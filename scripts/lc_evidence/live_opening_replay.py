"""#398. Compare pre-specified opening states on certified finite histories.

Root is a decision after inheritance, before innovation one. Every weight
uses a full prefix of the same history as its outcome. Never price a leaf.
Only the aggregate report may be published.
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import live_opening_report as report, live_replay as old
from .record import (ROOT, VERIFY, check_hashes, digest, finish, fingerprints, months,
                     private_directory, read, require, write_json)

DOC = ROOT/"references/lc_evidence_live_opening_replay_20261225.json"
OUT = VERIFY/DOC.name
P = read(DOC)
op = report.op
FILES = list(dict.fromkeys([*report.FILES, report.OUT, *old.FILES, old.OUT, DOC,
                            Path(__file__).resolve()]))
N = 14
WITHOUT_Q = [0, 2, 3]
LEVELS = ("q", "physical", "inv")
DATES = months("2024-04", "2025-09")


def horizons(depth):
    require(depth in P["depths"], "Registered depths")
    return [h for h in P["horizons"] if h < depth]


def clock(panel, h):
    """Exactly the 14 #391 starting months. Only a June start is aligned to April."""
    require(h in P["horizons"] and [a["month"] for a in panel] == DATES[1:], "17 consecutive levels")
    y = old.windows(panel, "material_622")[:, :h, :]
    dates = [dict(root=DATES[j], start=DATES[j+1], before=DATES[j+h-1], end=DATES[j+h],
                  aligned=int(DATES[j+1] == P["early"])) for j in range(N)]
    require(sum(x["aligned"] for x in dates) == 1 and dates[1]["root"] == "2024-05",
            "One aligned opening")
    def values(key):
        return np.asarray([row[key] for row in panel], dtype=float)
    price = np.log(values("spot"))-np.log(values("cpi"))
    basis = np.log(values("close1"))-np.log(values("spot"))
    changes = np.column_stack((np.diff(price), np.diff(np.log(values("q"))),
                               np.diff(np.log(values("U"))), basis[1:]))
    actual = changes[h-2:h-2+N]
    cover = (values("U")/values("q"))[h-1:h-1+N]
    require(actual.shape == (N, 4) and y.shape == (N, h, 2) and cover.shape == (N,)
            and np.isfinite(actual).all() and np.isfinite(y).all() and np.all(cover > 0.),
            "Calendar, prices and primary tonnes")
    if h == 4:
        np.testing.assert_allclose(actual, old.observed(panel, "spot", "close"), rtol=0., atol=1.e-13)
    return dict(dates=dates, signals=y, actual=actual, cover=cover)


def weights(paths, blocks, sd, role):
    """Omit the two start observations lacking a complete 1:2:1 demand history."""
    h = blocks.shape[1]
    require(h in P["horizons"] and paths.shape == (8**h, h, 2) and role in P["signals"]
            and blocks.shape == (N, h, 2) and min(sd) > 0., "Signal prefixes and history count")
    def distance(k, offset):
        left = blocks[:, offset:, k]/sd[k]
        right = paths[:, offset:, k]/sd[k]
        return ((left*left).sum(1)[:, None]+(right*right).sum(1)[None, :]-2*left@right.T)
    d, c = distance(0, 2), distance(1, 0)
    w = old.kernel(d, c, role, 1.)
    if h == 4:
        both = old.deviations(paths, blocks, sd, 2)
        np.testing.assert_allclose(w, old.kernel(*both, role, 1.), rtol=0., atol=1.e-14)
    return w


def inputs(study):
    panel = old.data.panel(study)
    levels, _ = op.empirical.monthly(study)
    rows = [r for r in levels if r["stage"] == "check"]
    require(len(rows) == len(panel) and all(
        a["month"] == b["month"] and a["label"] == b["label"] and
        abs(a["primary_t"]-b["q"]) <= 1.e-8 and abs(a["smelter_t"]-b["U"]) <= 1.e-8
        for a, b in zip(rows, panel, strict=True)), "364 vs 390 survey and original primary tonnes")
    sd = (old.news.filtered()["material_622"],
          read(old.tree.sc.cost.OUT)["settings"]["composite"]["sigma"])
    return {h: clock(panel, h) for h in P["horizons"]}, sd


def extract(t, v, depth, expected):
    """Recover dynamic nodes only, checking the terminal node count but never scoring it."""
    require(len(v) == depth+1 and len(expected) == depth+1 and
            all(a.shape == (8**j, t.nu) for j, a in enumerate(v)) and
            all(row["n"] == 8**j and row["terminal"] == (j == depth)
                for j, row in enumerate(expected)), "Depth and terminal boundary")
    x = t.state(v[:depth])
    np.testing.assert_allclose(x[0][0], report.independent.opening(t), atol=1.e-11, rtol=0.)
    goods = []
    q0 = t.m.c0.q
    for j, s in enumerate(x):
        z = t.allocation(s, v[j])
        ratio = z["physical"]/z["q"]
        require(min(z[k].min() for k in ("physical", "q", "spot", "forward")) > 0.,
                "Positive levels for logs")
        actual = [ratio.mean(), ratio.min(), ratio.max(), z["q"].mean()/q0,
                  z["physical"].mean()/q0, z["inv"].mean()/q0]
        filed = [expected[j][key] for key in ("mean_ratio", "low", "high", "q",
                                               "all_goods", "unsold")]
        np.testing.assert_allclose(actual, filed, rtol=0., atol=1.e-11)
        goods.append({k: z[k] for k in (*LEVELS, "spot", "forward")})
    gross = float(goods[0]["physical"][0]/q0)
    free = float(goods[0]["inv"][0]/q0)
    inherited = float(x[0][0, 18]/q0)
    require(abs(inherited+t.protected/q0-t.opening) <= 1.e-12, "Inherited gross goods")
    root = dict(opening=float(t.opening), initial_free=inherited, gross=gross, free=free,
                gross_change=gross-t.opening, free_change=free-inherited,
                output=float(goods[0]["q"][0]/q0), spot=float(goods[0]["spot"][0]/t.m.c0.spot))
    return x, goods, root


def histories(t, x, goods, h):
    require(h in P["horizons"] and h < len(x) == len(goods), "No terminal outcomes")
    seq = np.asarray(list(product(range(8), repeat=h)))
    projected = old.schedule(t.m.eps[1::2, :3][seq], np.asarray(t.m.primitive[:2]),
                             old.news.kernel("original"))
    for j in range(h):
        now = np.repeat(x[j+1][:, :2], 8**(h-j-1), axis=0)
        before = np.repeat(x[j][:, :2], 8**(h-j), axis=0)
        np.testing.assert_allclose(now-before*[.8, .75], projected[:, j], rtol=0., atol=1.e-11)
    z = goods[h]
    changes = [np.log(z[k]/np.repeat(goods[h-1][k], 8)) for k in ("spot", "q", "physical")]
    y = np.column_stack([*changes, np.log(z["forward"]/z["spot"])])
    require(y.shape == (8**h, 4) and np.isfinite(y).all(), "Four outcomes per retained history")
    return dict(paths=projected, changes=y, cover=z["physical"]/z["q"],
                levels=np.column_stack([z[k]/t.m.c0.q for k in LEVELS]),
                zero=abs(z["inv"]) <= op.T["raw"])


def scores(truth, sample, sd, role, identity):
    """Average log changes and ratios *within* each dated prefix, before scoring."""
    y = truth["actual"]
    w = weights(sample["paths"], truth["signals"], sd, role)
    fit = w@sample["changes"]
    est = w@sample["cover"]
    units = w@sample["levels"]
    floor = w@sample["zero"]
    neff = 1./(w*w).sum(1)
    target = truth["cover"]
    low, high = float(sample["cover"].min()), float(sample["cover"].max())
    outside = (target < low) | (target > high)
    if role == "prior":
        np.testing.assert_allclose(fit, np.broadcast_to(sample["changes"].mean(0), fit.shape),
                                   atol=1.e-11, rtol=0.)
    res = old.metrics(y, fit)
    benchmark = np.sqrt((y*y).mean(0))
    squared = ((fit-y)/benchmark)**2
    joint = np.sqrt(squared.mean(1))
    reduced = np.sqrt(squared[:, WITHOUT_Q].mean(1))
    require(abs(np.sqrt(np.mean(joint**2))-res["joint"]) < 1.e-11, "Same zero benchmark")
    summary = dict(h=identity["h"], role=role, n=N, support=len(sample["cover"]),
                   joint=res["joint"], without_q=float(np.sqrt(np.mean(reduced**2))),
                   rmse=res["rmse"], agreement=res["agreement"],
                   neff=[float(neff.min()), float(neff.max())], peak_weight=float(w.max()),
                   zero=float(floor.mean()), units=units.mean(0).tolist(),
                   cover=dict(mean=float(est.mean()), actual=float(target.mean()),
                              rmse=float(np.sqrt(np.mean((target-est)**2))),
                              outside=int(outside.sum()), fraction=float(outside.mean()),
                              below=int((target < low).sum()), above=int((target > high).sum()),
                              low=low, high=high))
    # The dated rows, including June-start scores, are strictly local.
    local = []
    for j, row in enumerate(truth["dates"]):
        r = dict(**identity, role=role, **row, joint=joint[j], without_q=reduced[j],
                 neff=neff[j], zero=floor[j], cover=est[j], target_cover=target[j],
                 outside=int(outside[j]))
        for k, key in enumerate(P["variable"]):
            r[key], r[key+"_actual"] = fit[j, k], y[j, k]
        for k, key in enumerate(LEVELS):
            r[key+"_unit"] = units[j, k]
        local.append(r)
    return summary, local


def reference391(trials, identity, summary):
    items = [a for a in trials if a["profile"] == "original" and a["passed"] and
             (a["mode"], a["term"]) == (identity["mode"], identity["term"])]
    require(len(items) == 1 and items[0]["solution"] == identity["solution"], "Original low tree")
    original = items[0]["central"][summary["role"]]
    for field in ("joint", "rmse", "neff", "zero", "agreement"):
        np.testing.assert_allclose(summary[field], original[field], rtol=1.e-12, atol=1.e-11)


def accepted(run, marks):
    """Only successful named steps. A rejected target may have a later accepted retry."""
    used, omitted = [], []
    for tag in op.P["cases"]:
        matches = [(i, row) for i, row in enumerate(run["trials"]) if row["tag"] == tag]
        ok = [(i, row) for i, row in matches if row["accepted"]]
        if not ok:
            omitted.append(dict(tag=tag, reason="rejected" if matches else "unreached"))
            continue
        i, row = ok[0]
        require(len(ok) == 1 and row["independent"] and row["opening"] == marks[tag]
                and i == matches[-1][0] and len(row["path"]) == run["depth"]+1 and
                row["solution"] and row["source"], "Only a certified named step")
        used.append((i, row))
    require([a["tag"] for _, a in used] == op.P["cases"][:run["reached"]], "Ordered targets")
    return used, omitted


def load_case(t, folder, entry, d):
    require(entry["tag"] in op.P["cases"] and entry["accepted"] and entry["independent"]
            and digest(folder/"audit.json") == entry["source"] and
            digest(folder/"solution.npz") == entry["solution"], "Target file identities")
    r = read(folder/"audit.json")
    check_hashes(r, op.FILES)
    require(r["passed"] and r["artifact"] == entry["solution"] and r["origin"] == t.origin
            and r["reference"] == t.anchor and r["source"] == t.artifact and
            r["opening"] == entry["opening"] and r["tag"] == entry["tag"] and
            (r["depth"], r["mode"], r["term"]) == (d, t.mode, t.closure), "Accepted target")
    t.opening = entry["opening"]
    with np.load(folder/"solution.npz", allow_pickle=False) as f:
        v = [f[f"v{j}"] for j in range(d+1)]
        x, goods, root = extract(t, v, d, entry["path"])
        for j, state in enumerate(x):
            np.testing.assert_allclose(f[f"x{j}"], state, rtol=0., atol=1.e-11)
    return x, goods, root


def evaluate(t, data, d, tag, solution, observed, sd, previous):
    x, goods, root = data
    summary, local = [], []
    key = dict(depth=d, mode=t.mode, term=t.closure, tag=tag, solution=solution)
    for h in horizons(d):
        values = histories(t, x, goods, h)
        for role in P["signals"]:
            item, rows = scores(observed[h], values, sd, role, dict(**key, h=h))
            if h == 4 and tag == "low":
                reference391(previous, key, item)
            summary.append(item)
            local.extend(rows)
    return dict(**key, root=root, scores=summary), local


def process(study, version, run, marks, observed, sd, previous):
    d, mode, term = (run[k] for k in ("depth", "mode", "term"))
    verified, omitted = accepted(run, marks)
    t, v = op.build(study, version, mode, term, d)
    require(t.id == 6 and t.lam == 1. and t.origin == run["original"] and
            t.artifact == run["source"] and t.anchor == run["anchor"] == t.opening,
            "Unchanged case 6, primitive innovations and inherited anchor")
    data = extract(t, v, d, run["reference"])
    low, rows = evaluate(t, data, d, "low", t.origin, observed, sd, previous)
    trials = [low]
    root = study/"实据校核_20261225"/"期初B"/mode/term/f"d{d}"
    for i, entry in verified:
        data = load_case(t, root/f"r{i:03}", entry, d)
        target, panel = evaluate(t, data, d, entry["tag"], entry["solution"], observed, sd, previous)
        trials.append(target)
        rows.extend(panel)
    return trials, rows, [dict(depth=d, mode=mode, term=term, **a) for a in omitted]


def run(study, version, dest):
    audit = report.validate(read(report.OUT))
    previous = old.validate(read(old.OUT))
    marks = op.covers(study)
    require(audit["marks"] == marks and list(marks) == op.P["cases"], "Frozen April reference")
    observed, sd = inputs(study)
    bench = {str(h): np.sqrt((r["actual"]**2).mean(0)).tolist() for h, r in observed.items()}
    np.testing.assert_allclose(bench["4"], previous["bench"], atol=1.e-12, rtol=0.)
    private_directory(dest)
    trials, rows, omitted = [], [], []
    for a in audit["runs"]:
        if a["depth"] not in P["depths"]:
            continue
        print("Opening replay", a["depth"], a["mode"], a["term"], flush=True)
        records, local, gaps = process(study, version, a, marks, observed, sd, previous["trials"])
        trials.extend(records)
        rows.extend(local)
        omitted.extend(gaps)
    aligned = [r for r in rows if r["aligned"]]
    require(len(rows) == N*len(aligned) and all(r["start"] == P["early"] and
            r["root"] == "2024-05" and r["end"] == {3: "2024-08", 4: "2024-09"}[r["h"]]
            for r in aligned), "One matching June start per score")
    return finish(dest, dict(sha256_lf=fingerprints(FILES), plan=P, estimated=False,
                             bench=bench, units=list(LEVELS), trials=trials,
                             omitted=omitted, n=len(rows), aligned_n=len(aligned)),
                  {"paths.csv": rows, "aligned.csv": aligned})


def validate(result):
    """Portable check of the exact set of named trials, clocks and error units."""
    check_hashes(result, FILES)
    audit = report.validate(read(report.OUT))
    previous = old.validate(read(old.OUT))
    require(result["plan"] == P and not result["estimated"] and result["units"] == list(LEVELS)
            and set(result["local_sha256"]) == {"paths.csv", "aligned.csv"}, "Published scope")
    np.testing.assert_allclose(result["bench"]["4"], previous["bench"], rtol=0., atol=1.e-12)
    expected, dropped = [], []
    for run_row in audit["runs"]:
        d = run_row["depth"]
        if d not in P["depths"]:
            continue
        case = dict(depth=d, mode=run_row["mode"], term=run_row["term"])
        used, gaps = accepted(run_row, audit["marks"])
        dropped.extend(dict(**case, **row) for row in gaps)
        expected.append((dict(**case, tag="low", solution=run_row["original"]),
                         run_row["anchor"], run_row["reference"]))
        expected.extend((dict(**case, tag=b["tag"], solution=b["solution"]),
                         b["opening"], b["path"]) for _, b in used)
    require(dropped == result["omitted"] and len(expected) == len(result["trials"]), "No exclusions")
    n = 0
    for (identity, opening, path), rec in zip(expected, result["trials"], strict=True):
        require(identity == {k: rec[k] for k in identity}, "Tree and trial order")
        r = rec["root"]
        require(r["opening"] == opening and r["initial_free"] > 0. and
                abs(r["gross_change"]-(r["gross"]-opening)) <= 1.e-12 and
                abs(r["free_change"]-(r["free"]-r["initial_free"])) <= 1.e-12, "Opening change")
        np.testing.assert_allclose([r["gross"], r["free"], r["output"], r["spot"]],
                                   [path[0][k] for k in ("all_goods", "unsold", "q", "P")],
                                   rtol=0., atol=1.e-11)
        require([(a["h"], a["role"]) for a in rec["scores"]] ==
                list(product(horizons(rec["depth"]), P["signals"])), "No terminal month or skipped role")
        for a in rec["scores"]:
            n += 1
            h = a["h"]
            c, ref = a["cover"], path[h]
            require(a["n"] == N and a["support"] == 8**h and
                    1.-1.e-12 <= a["neff"][0] <= a["neff"][1] <= 8**h+1.e-8 and
                    0. < a["peak_weight"] <= 1. and 0. <= a["zero"] <= 1.+1.e-12 and
                    c["below"]+c["above"] == c["outside"] and
                    abs(c["outside"]-c["fraction"]*N) < 1.e-12 and
                    0 <= c["outside"] <= N and c["low"]-1.e-11 <= c["mean"] <= c["high"]+1.e-11 and
                    c["rmse"]+1.e-11 >= abs(c["actual"]-c["mean"]), "Weight and support units")
            np.testing.assert_allclose([c["low"], c["high"]], [ref["low"], ref["high"]],
                                       rtol=0., atol=1.e-11)
            if a["role"] == "prior":
                np.testing.assert_allclose([*a["units"], c["mean"], a["zero"]],
                                           [ref["q"], ref["all_goods"], ref["unsold"],
                                            ref["mean_ratio"], ref["zero"]/8**h],
                                           rtol=0., atol=1.e-11)
            if rec["tag"] == "low" and h == 4:
                reference391(previous["trials"], identity, a)
            norm = np.divide(a["rmse"], result["bench"][str(h)])
            require(norm.shape == (4,) and np.all(norm >= 0) and
                    abs(np.linalg.norm(norm)/2.-a["joint"]) < 1.e-11 and
                    abs(np.linalg.norm(norm[WITHOUT_Q])/np.sqrt(3.)-a["without_q"]) < 1.e-11,
                    "Fixed full and excluding-production zero benchmarks")
    require(n == result["aligned_n"] and n*N == result["n"], "One aligned row per role and horizon")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--version", choices=["A", "B"], required=True)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--public", action="store_true")
    args = p.parse_args()
    result = validate(run(args.study, args.version, args.dest))
    if args.public:
        write_json(OUT, result)
