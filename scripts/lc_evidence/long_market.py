"""Conditional market diagnostics on every frozen 120-month trajectory, failures included."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from . import linked_market as lm, long_rule as lr
from .record import (VERIFY, check_hashes, digest, fingerprints, private_directory,
                     read, require, write_json)

mj = lm.mj
FILES = list(dict.fromkeys([*lm.FILES, lm.OUT, *lr.FILES, lr.OUT, Path(__file__).resolve()]))
OUT = VERIFY/"lc_evidence_long_market_20261223.json"
STARTS = dict(early_fixed=[20, 36], late_fixed=[60, 76, 92],
              early_rolling=list(range(20, 45)), crossing=list(range(45, 60)),
              late_rolling=list(range(60, 105)), rolling=list(range(20, 105)))
PLAN = dict(groups=lr.PLAN["groups"], origins=STARTS, length=16, shares=lm.PLAN["shares"],
            grid=lm.PLAN["grid"], metrics=mj.METRICS, replay=[20, 59, 60, 119],
            treatment="All 16 paths per group. Retain every failed and post-failure window.")
FIELDS = ["q", "spot", "inv", "forward"]


def market():
    prior = read(lm.OUT)
    check_hashes(prior, lm.FILES)
    y = np.array(mj.validate(read(mj.OUT))["windows"]["matched"]["observed"])
    require(y.shape == (48,) and prior["envelope"] == [min(y), max(y)], "Same observed clocks")
    return prior["envelope"]


def sources():
    raw = read(lr.OUT)
    require(set(raw) == set(PLAN["groups"]), "Original groups")
    for key, v in raw.items():
        check_hashes(v, lr.FILES)
        require(v["plan"] == lr.PLAN and key == v["group"] and
                np.array_equal(v["tape"], lr.tapes(key)), "Same design and innovations")
    require(len({r["fit"] for r in raw.values()}) == 1, "Linked rule")
    return {key: raw[key] for key in PLAN["groups"]}


def source_rows(root, key, report):
    """Keep the entire failure ledger, even before the first statistical window."""
    folder = root/("宽域检查"+key)
    archive = folder/"nodes.jsonl.gz"
    require(read(folder/"audit.json") == report and digest(archive) == report["nodes"], "Node archive")
    paths, tree = [], {}
    with gzip.open(archive, "rt", encoding="utf8") as stream:
        for line in stream:
            obj = json.loads(line)
            r, t, i = obj["result"], obj["t"], obj["index"]
            if obj["tag"] == "paths":
                require((t-3, i) == divmod(len(paths), 16), "Calendar order")
                paths.append(r)
            else:
                require(key == "additional" and obj["tag"] in ("tree", "sample"), "Opening checks")
                tree.setdefault(str(t), []).append(r)
    require(len(paths) == 117*16 and {k: lr.br.stats(v) for k, v in tree.items()} ==
            report.get("tree", {}), "Opening and path sizes")
    bad = np.zeros((16, 120), dtype=bool)
    for t in range(3, 120):
        day = paths[(t-3)*16:(t-2)*16]
        require(lr.br.stats(day) == report["dated"][str(t)], "Original tolerances")
        bad[:, t] = [not lr.br.rd.score(r)["ok"] for r in day]
    failed = [np.flatnonzero(row).tolist() for row in bad]
    require(report["first"] == [row[0] if row else None for row in failed] and
            report["first60"] == int((~bad[:, :60].any(1)).sum()) and
            report["complete"] == int((~bad.any(1)).sum()), "No path selection")
    return paths[17*16:], bad


def reconstruct(m, policy, records):
    """Recover physical stock from the signed gap. Never replace it by truncated rush."""
    x = np.asarray([r["x"] for r in records])
    gap = np.array([r["current_gap"] for r in records])
    z = {name: np.array([r["current"][name] for r in records]) for name in FIELDS}
    a = m.p.inventory_survival
    require(x.shape == (1600, m.ns) and (a, m.e, m.tau, m.late, m.share) ==
            (.99, .25, .5, .25, .25), "Unchanged stock accounting")
    old = a*x[:, 18]
    z["physical"] = z["q"]+old-(gap+old)/m.share
    require((z["physical"] > z["inv"]).all() and np.min(list(z.values())) > 0., "Positive levels")
    # The next date is 16 rows ahead on the same path. Nothing is rolled across histories.
    advance = z["physical"]-z["inv"]
    due = (1-m.late)*x[16:, 5]+m.late*x[:-16, 5]
    errors = dict(commitment=x[16:, 19]-due, stock=x[16:, 18]-z["inv"][:-16],
                  quantity=x[16:, 4]-z["q"][:-16], advance=advance[:-16]-m.e*x[16:, 19]/a,
                  hurry=np.maximum(gap, 0.)-np.array([r["current"]["hurry"] for r in records]),
                  basis=z["forward"]-z["spot"]-np.array([r["basis"] for r in records]))
    replay = []
    for t in PLAN["replay"]:
        sl = slice((t-20)*16, (t-19)*16)
        v = policy(x[sl])
        require("window" not in v or np.max(abs(v["window"])) == 0., "No temporary window")
        replay.extend([v[k]-u[sl] for k, u in z.items()])
        replay.extend([advance[sl]-m.e*v["due_next"]/a,
                       v["due_next"]-((1.-m.late)*v["c"]+m.late*x[sl, 5]),
                       advance[sl]-v["earmarked"]-v["client"]])
    errors["replay"] = np.asarray(replay)
    audit = {k: float(np.max(abs(v))) for k, v in errors.items()}
    require(np.isfinite(list(audit.values())).all() and max(audit.values()) < 1.e-11, "Inventory identity")
    return {k: v.reshape(100, 16).T for k, v in z.items()}, audit


def scores(z):
    """One row per 16-level window per original path. Evaluate the inventory continuum in blocks."""
    series = [mj.model(z, share) for share in PLAN["shares"].values()]
    profiles, lows, vertices = [], [], []
    for t in STARTS["rolling"]:
        i = t-20
        w = {k: v[:, i:i+16] for k, v in z.items()}
        profiles.append(np.stack([mj.profiles(x[:, i:i+15]) for x in series], axis=1))
        low, vertex = mj.bound(series[0][:, i:i+15], *mj.surface(w, PLAN["grid"]))
        lows.append(low)
        vertices.append(vertex)
    return np.stack(profiles, 1), np.stack(lows, 1), np.stack(vertices, 1)


def flags(bad, starts):
    direct = np.column_stack([bad[:, t:t+16].any(1) for t in starts])
    prior = np.column_stack([bad[:, :t].any(1) for t in starts])
    return dict(direct=int(direct.sum()), prior=int(prior.sum()), through_end=int((direct | prior).sum()),
                ever=int(bad.any(1).sum()*len(starts)))


def describe(values, bad, starts, bounds):
    take = np.array(starts)-20
    x, lower, vertex = (v[:, take] for v in values)
    lo, hi = bounds["partial"]
    separated = lower > hi+mj.PLAN["separation"]
    qb = x[:, :, 0, 4]
    qlo, qhi = bounds["qb"]
    inside_qb = (qb >= qlo) & (qb <= qhi)
    views = {}
    for j, key in enumerate(PLAN["shares"]):
        y = x[:, :, j]
        b = y[:, :, 6]
        inside = (b >= lo) & (b <= hi)
        views[key] = dict(median=np.median(y, axis=(0, 1)).tolist(), partial=mj.describe(b),
                          inside=int(inside.sum()), paths=int(inside.any(1).sum()),
                          joint=int((inside & inside_qb).sum()))
    return dict(n=int(lower.size), failure=flags(bad, starts), views=views, lower=float(lower.min()),
                vertex=float(vertex.min()), above=int(separated.sum()),
                cannot_exclude_both=int((~separated & inside_qb).sum()))


def verify_group(group, original, bounds):
    bad = np.zeros((16, 120), dtype=bool)
    require(len(group["failures"]) == 16 and max(group["inventory"].values()) < 1.e-11 and
            group["complete"] == original["complete"] and group["first60"] == original["first60"],
            "Full failure ledger")
    for i, failure in enumerate(group["failures"]):
        require(all(3 <= t < 120 for t in failure) and failure == sorted(set(failure)) and
                original["first"][i] == (failure[0] if failure else None), "First and later failures")
        bad[i, failure] = True
    require(bad.sum(0)[3:].tolist() == [original["dated"][str(t)]["bad"] for t in range(3, 120)],
            "All failed dates")
    for key, starts in STARTS.items():
        d = group[key]
        n = 16*len(starts)
        require(d["n"] == n and d["failure"] == flags(bad, starts) and
                d["lower"] <= d["vertex"]+1.e-12 and 0 <= d["above"] <= n and
                (d["above"] == n) == (d["lower"] > bounds["partial"][1]+mj.PLAN["separation"])
                and 0 <= d["cannot_exclude_both"] <= n-d["above"], "Complete windows")
        require(list(d["views"]) == list(PLAN["shares"]), "Stock views")
        for view in d["views"].values():
            partial = view["partial"]
            require(partial == sorted(partial) and partial[1] == view["median"][6] and
                    d["lower"] <= partial[0]+1.e-10 and len(view["median"]) == len(mj.METRICS) and
                    0 <= view["paths"] <= min(16, view["inside"]) and
                    view["inside"] <= view["paths"]*len(starts) and
                    0 <= view["joint"] <= view["inside"] <= n-d["above"] and
                    view["joint"] <= d["cannot_exclude_both"], "Views and frequencies")
    roll = group["rolling"]
    parts = [group[k] for k in ("early_rolling", "crossing", "late_rolling")]
    for field in ("n", "above", "cannot_exclude_both"):
        require(roll[field] == sum(q[field] for q in parts), "Boundary windows")
    for key in PLAN["shares"]:
        require(roll["views"][key]["inside"] == sum(q["views"][key]["inside"] for q in parts),
                "Rolling counts")


def opening(source):
    # This is one common initial tree. Its t=4 checks are the stored subsample only.
    record = source["additional"]["tree"]
    require([record[str(t)]["n"] for t in range(5)] == [1, 16, 256, 4096, 512],
            "Full opening and preselected fourth-date sample")
    return {k: [q["n"], q["bad"]] for k, q in record.items()}


def validate(report):
    check_hashes(report, FILES)
    source = sources()
    require(report["plan"] == PLAN and report["bounds"]["partial"] == market() and
            report["opening"] == opening(source) and
            list(report["groups"]) == PLAN["groups"] and report["estimation_ready"] is False,
            "Scope")
    for k, v in report["groups"].items():
        verify_group(v, source[k], report["bounds"])
    return report


def run(base, root, out):
    private_directory(out)
    source = sources()
    fit = read(root/"宽域A/fit.json")
    check_hashes(fit, lr.FILES)
    require(fit["plan"] == lr.PLAN and fit["parent"] == digest(root/"过渡A/fit.json") and
            fit["rule"] == digest(root/"宽域A/bridge.npz") and
            fit["terminal"] == digest(root/"远期拓展A/fit.json") and
            source["paired"]["fit"] == digest(root/"宽域A/fit.json"), "Frozen wider family")
    obs = mj.profiles(mj.observations(base, base/"夜间推进_20261223")[0][:, :15])
    np.testing.assert_allclose(obs[:, 6], read(mj.OUT)["windows"]["matched"]["observed"],
                               rtol=0., atol=1.e-11)
    bounds = dict(partial=market(), qb=[float(obs[:, 4].min()), float(obs[:, 4].max())])
    rec = dict(plan=PLAN, sha256_lf=fingerprints(FILES), groups={}, bounds=bounds,
               opening=opening(source), estimation_ready=False)
    m, f = lr.cn.c.load(base/"夜间推进_20261223", mj.main.ROLES["reference"])
    policy = lr.probe.load(m, f, root/"远期拓展A")
    for key, report in source.items():
        data, bad = source_rows(root, key, report)
        z, audit = reconstruct(m, policy, data)
        values = scores(z)
        group = rec["groups"][key] = dict(inventory=audit, complete=report["complete"],
                                         first60=report["first60"],
                                         failures=[np.flatnonzero(row).tolist() for row in bad])
        for label, starts in STARTS.items():
            group[label] = describe(values, bad, starts, bounds)
        print(key, group["complete"], max(audit.values()), group["rolling"]["above"], flush=True)
    write_json(out/"audit.json", validate(rec))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("base", "root", "out"):
        cli.add_argument("--"+name, type=Path, required=True)
    args = cli.parse_args()
    run(args.base, args.root, args.out)
