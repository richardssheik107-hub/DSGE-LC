"""Re-cut archived random histories into same-length samples. No model selection or refit."""
import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from . import market_joint as mj
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

main, wr = mj.main, mj.wr
OUT = VERIFY/"lc_evidence_matched_windows_20261223.json"
FILES = [*mj.FILES, mj.OUT, Path(__file__).resolve()]
FIELDS = ["spot", "q", "inv", "physical", "forward"]
VIEWS = list(mj.SHARES)
AUX = main.fw.PLAN["batches"]
PLAN = dict(roles=main.ROLES, panel=[256, 69], auxiliary=AUX, window="matched", levels=16, first=4,
            stride=16, shares=mj.SHARES, grid=mj.PLAN["grid"], margin=mj.PLAN["separation"],
            model="Archived G6 random histories at original scales. No deterministic stress pooling.",
            sensitivity="Every rolling origin. No independence assumption. No spliced histories.")
TABLES = ["origins.csv", "paths.csv"]


def envelope():
    source = mj.validate(read(mj.OUT))["windows"]["matched"]
    y = source["observed"]
    require(len(y) == 48 and min(y) < 0 < max(y), "Observed clocks")
    return [min(y), max(y)]


def origins(t):
    return list(range(PLAN["first"], t-PLAN["levels"]+1, PLAN["stride"]))


def archives(root, key):
    """Replay index and sign checks, retaining each full available random horizon."""
    ref, update = main.fw.inputs()[key]
    require(ref["complete"] and update["iid"] and ref["policy"] == update["policy"] and
            ref["frozen"] == update["correction"], "Original checks")
    require(digest(root/"原料投影政策"/key/"rule.npz") == ref["frozen"] and
            digest(root/"原料随机"/key/"order6.npz") == ref["policy"], "Frozen hashes")
    info, z = wr.repack(root/"双窗实物B"/key, key, ref)
    target = read(wr.OUT)["cases"][key]
    require(info["valid"] and all(target[k] == v for k, v in info.items()), "Main panel")
    yield "panel", {k: z[:, :, wr.fo.pc.KEYS.index(k)] for k in FIELDS}
    with main.tr.settings() if key in main.tr.KEYS else nullcontext():
        tapes = dict([*main.tr.pa.tapes(), *main.tr.pt.ft.tapes()])
    signs = [*wr.wr.tape().reshape(256, 69)]
    for directory, report, field, groups in [
            ("原料投影冻结", ref, "archive", ("matched", "second", "holdout")),
            ("投影扩展", update, "audit", ("fresh",))]:
        folder = root/directory/key
        require(digest(folder/"audit.json") == report[field], "Original archive")
        raw = rows(folder/"rows.csv", report["local"]["rows.csv"])
        for batch in groups:
            t = tapes[batch]
            n, length = t.shape
            signs.extend(t[:, :69])
            block = [r for r in raw if r["tag"] == batch]
            block.sort(key=lambda r: (int(r["path"]), int(r["t"])))
            require(n == AUX[batch] and len(block) == n*length and
                    all((int(r["path"]), int(r["t"])) == divmod(i, length) and
                        int(r["sign"]) == t.flat[i] and r["valid"] == "True" and
                        float(r["peak"]) <= 1.e-8 and abs(float(r["settlement"])) <= 1.e-12 and
                        float(r["floor"]) > 0. for i, r in enumerate(block)), "All random rows")
            yield batch, {k: np.array([float(r[k]) for r in block]).reshape(n, length) for k in FIELDS}
    require(len(np.unique(np.array(signs), axis=0)) == len(signs), "Repeated sign path within rule")


def evaluate(z):
    """Each origin uses its own 16-level chart and OLS. Batch to limit memory."""
    n, t = z["spot"].shape
    require(all(v.shape == (n, t) and np.isfinite(v).all() and (v > 0).all() for v in z.values())
            and (z["physical"] > z["inv"]).all(), "Positive records")
    xs = [mj.model(z, s) for s in mj.SHARES.values()]
    out = np.empty((n, t-15, 5))
    for start in range(t-15):
        obs = slice(start, start+15)
        for j, x in enumerate(xs):
            out[:, start, j] = mj.profiles(x[:, obs])[:, 6]
        for a in range(0, n, 32):
            sl = slice(a, a+32)
            sub = {k: v[sl, start:start+16] for k, v in z.items()}
            g, eps = mj.surface(sub, PLAN["grid"])
            floor, vertex = mj.bound(xs[0][sl, obs], g, eps)
            out[sl, start, 3] = floor
            out[sl, start, 4] = vertex
    require(np.isfinite(out).all() and (out[:, :, 3:4] <= out[:, :, :3]+1.e-10).all(), "Bounds")
    return out, np.stack([mj.profiles(x)[:, 6] for x in xs], axis=1)


def count(x, limits):
    a, b = limits
    inside = (x >= a) & (x <= b)
    return dict(range=mj.describe(x), below=int((x < a).sum()), inside=int(inside.sum()),
                above=int((x > b).sum()), fraction=float(inside.mean()), paths=int(inside.any(1).sum()))


def describe(values, limits):
    out = dict(windows=values.shape[1], views={k: count(values[:, :, i], limits)
                                               for i, k in enumerate(VIEWS)})
    if values.shape[-1] > 3:
        floor, vertex = values[:, :, 3], values[:, :, 4]
        sep = floor > limits[1]+PLAN["margin"]
        out.update(floor=float(floor.min()), vertex=float(vertex.min()), separated=int(sep.sum()),
                   all_separated=int(sep.all(1).sum()), grid_above=int((vertex > limits[1]).sum()),
                   any_view=int(((values[:, :, :3] >= limits[0]) &
                                 (values[:, :, :3] <= limits[1])).any((1, 2)).sum()))
    return out


def summarize(x, full, limits):
    n, length = x.shape[0], x.shape[1]+15
    selected = origins(length)
    cuts = x[:, selected]
    result = dict(paths=n, length=length, starts=selected, disjoint=describe(cuts, limits),
                  rolling=describe(x, limits), whole=describe(full[:, None], limits),
                  positions=[describe(x[:, j:j+1], limits) for j in selected])
    if n == 256:
        result["groups"] = [describe(c, limits) for c in np.split(cuts, 4)]
    return result


def replay(root, key, z, index):
    """Post hoc: check a rare history from its true initial state, including all future branches."""
    with main.tr.settings() if key in main.tr.KEYS else nullcontext():
        m, policy, meta = main.tr.pr.load_rule(key, root/"原料投影政策", root/"原料随机")
    ref = main.fw.inputs()[key][0]
    require(meta["policy"] == ref["policy"] and meta["correction"] == ref["frozen"], "Same rule")
    main.fa.check_model(m)
    require(np.array_equal(m.eps[:, 0], np.repeat([-1, 1], 8)), "Order of demand signs")
    signs = wr.wr.tape().reshape(256, 69)[index]
    state = m.base[None, :].copy()
    state[:, :4] += m.eps[signs[0]]*m.p.shock_scales
    history, gap = [], 0.
    for j in range(69):
        history.append(state[0].copy())
        controls = policy(state)
        gap = max(gap, max(abs(float(controls[k][0])-z[k][index, j]) for k in FIELDS))
        if j+1 < 69:
            state = m.successors(state, controls)[:, signs[j+1]]
    audit = []
    for block in np.array_split(np.array(history), 9):
        audit.extend(main.fa.audit(m, block, policy))
    require(len(audit) == 69 and gap < 1.e-11, "Complete replay")
    return dict(index=int(index), gap=float(gap), nodes=len(audit), peak=max(r["peak"] for r in audit),
                floor=min(r["floor"] for r in audit), settlement=max(abs(r["settlement"]) for r in audit))


def diagnose(root, key, z, x, limits, qb):
    """Explore non-separated cases after seeing them. Stock never enters corr(q,b)."""
    tape = wr.wr.tape().reshape(256, 69)
    demand = 2*(tape//8)-1
    constant = np.ptp(np.lib.stride_tricks.sliding_window_view(demand, 16, axis=1), axis=2) == 0
    unresolved = x[:, :, 3] <= limits[1]+PLAN["margin"]
    matrix = mj.model(z, .5)
    rare = []
    for i, j in np.argwhere(unresolved | constant):
        u = matrix[i:i+1, j:j+15]
        profile = mj.profiles(u)[0]
        v = u[0, :, 2:]
        design = np.column_stack((np.ones(15), u[0, :, :2]))
        residual = v-design@np.linalg.lstsq(design, v, rcond=None)[0]
        fraction = np.linalg.norm(residual, axis=0)/np.linalg.norm(v-v.mean(0), axis=0)
        rare.append(dict(path=int(i), start=int(j), constant=int(demand[i, j]) if constant[i, j] else 0,
                         unresolved=bool(unresolved[i, j]), partial=x[i, j, :3].tolist(),
                         pq=float(profile[0]), qb=float(profile[4]), residual_share=fraction.tolist()))
    indices = np.flatnonzero((constant | unresolved).any(1))
    return dict(uncertified=int(unresolved.sum()), cases=rare, qb_range=qb,
                within_qb=sum(row["unresolved"] and qb[0] <= row["qb"] <= qb[1] for row in rare),
                replay=[replay(root, key, z, i) for i in indices])


def check_followup(d, panel, limits):
    expected = 256*54-panel["rolling"]["separated"]
    a, b = d["qb_range"]
    pending = [r for r in d["cases"] if r["unresolved"]]
    require(-1. <= a < b <= 1. and expected == len(pending) == d["uncertified"] and
            d["within_qb"] == sum(a <= r["qb"] <= b for r in pending), "Cross-check bounds")
    for i, view in enumerate(VIEWS):
        count_in = sum(limits[0] <= r["partial"][i] <= limits[1] for r in pending)
        require(count_in == panel["rolling"]["views"][view]["inside"], "Rare cases")
    require({v["index"] for v in d["replay"]} == {r["path"] for r in d["cases"]} and
            all(r["gap"] < 1.e-11 and r["nodes"] == 69 and r["peak"] <= 1.e-8 and
                r["floor"] > 0. and r["settlement"] <= 1.e-12 for r in d["replay"]), "Dynamic replay")


def check_counts(report, n, width, limits, check_range=True):
    require(report["windows"] == width and list(report["views"]) == VIEWS, "Scope")
    for row in report["views"].values():
        total = n*width
        require(0 <= row["below"] <= total and 0 <= row["above"] <= total and
                0 <= row["paths"] <= min(n, row["inside"]) and row["paths"]*width >= row["inside"]
                and row["inside"]+row["below"]+row["above"] == total, "Path versus window counts")
        close(row["fraction"], row["inside"]/total)
        lo, mid, hi = row["range"]
        require(-1 <= lo <= mid <= hi <= 1 and (lo > limits[1]) == (row["above"] == total)
                and (hi < limits[0]) == (row["below"] == total), "Range")
    if check_range:
        require(report["floor"] <= report["vertex"] and
                0 <= report["all_separated"] <= n-report["any_view"] <= n and
                report["all_separated"]*width <= report["separated"] <= report["grid_above"] <= n*width
                and (report["separated"] == n*width) == (report["floor"] > limits[1]+PLAN["margin"])
                and all(row["paths"] <= report["any_view"] and row["above"] >= report["separated"]
                        for row in report["views"].values()), "Continuous comparison")


def validate(v):
    check_hashes(v, FILES)
    limits = envelope()
    require(v["plan"] == PLAN and v["envelope"] == limits and list(v["cases"]) == list(main.ROLES)
            and v["estimation_ready"] is False, "Protocol")
    require(list(v["exploratory"]) == list(main.ROLES), "Post-hoc audit")
    prev = read(mj.OUT)["windows"]["matched"]
    for role, batches in v["cases"].items():
        require(list(batches) == ["panel", *AUX], "All archives")
        for tag, r in batches.items():
            n = 256 if tag == "panel" else AUX[tag]
            length = dict(fresh=120, holdout=96 if role == "reference" else 120).get(tag, 69)
            cuts = origins(length)
            require(r["paths"] == n and r["length"] == length and r["starts"] == cuts
                    and len(r["positions"]) == len(cuts), "Dates")
            check_counts(r["disjoint"], n, len(cuts), limits)
            check_counts(r["rolling"], n, length-15, limits)
            check_counts(r["whole"], n, 1, limits, False)
            for x in r["positions"]:
                check_counts(x, n, 1, limits)
            if tag == "panel":
                check_followup(v["exploratory"][role], r, limits)
                require(len(r["groups"]) == 4, "Batches")
                for x in r["groups"]:
                    check_counts(x, 64, len(cuts), limits)
                last = r["positions"][-1]
                # Section 207's normalization M also used the extra level at index 68.
                # Exactly reproduce that bound separately. The disjoint cuts use only their 16 levels.
                close(r["prior_scale_floor"], prev["omissions"][role+"/0"]["lo"])
                for view in VIEWS:
                    np.testing.assert_allclose(last["views"][view]["range"],
                                               prev["model"][role+"/"+view]["partial"],
                                               rtol=0., atol=1.e-10)
            for parts in [r["positions"], r.get("groups", [r["disjoint"]])]:
                require(sum(x["separated"] for x in parts) == r["disjoint"]["separated"],
                        "Bound totals")
                for view in VIEWS:
                    for k in ("below", "inside", "above"):
                        require(sum(x["views"][view][k] for x in parts) ==
                                r["disjoint"]["views"][view][k], "Disjoint window totals")
    return v


def run(base, out):
    private_directory(out)
    limits = envelope()
    audit = dict(plan=PLAN, envelope=limits, cases={}, estimation_ready=False, sha256_lf=fingerprints(FILES))
    audit["exploratory"] = {}
    night = base/"夜间推进_20261223"
    measured = mj.profiles(mj.observations(base, night)[0][:, :15])
    np.testing.assert_allclose(measured[:, 6], read(mj.OUT)["windows"]["matched"]["observed"],
                               atol=1.e-11, rtol=0.)
    qb = [float(measured[:, 4].min()), float(measured[:, 4].max())]
    records, paths = [], []
    for role, key in main.ROLES.items():
        groups = audit["cases"][role] = {}
        for tag, z in archives(base/"夜间推进_20261223", key):
            x, full = evaluate(z)
            report = groups[tag] = summarize(x, full, limits)
            if tag == "panel":
                audit["exploratory"][role] = diagnose(night, key, z, x, limits, qb)
                archive = {k: v[:, 52:69] for k, v in z.items()}
                pooled = []
                for j in range(0, 256, 32):
                    block = {k: v[j:j+32] for k, v in archive.items()}
                    g, eps = mj.surface(block, PLAN["grid"])
                    lo, _ = mj.bound(mj.model(block, 0.)[:, :15], g[:, :15], eps[:, :15])
                    pooled.append(lo.min())
                report["prior_scale_floor"] = float(min(pooled))
            print(role, tag, report["disjoint"]["separated"], report["rolling"]["separated"],
                  report["rolling"]["floor"], report["rolling"]["vertex"], flush=True)
            for j, tape in enumerate(x):
                path = dict(role=role, group=tag, path=j)
                paths.append(dict(path, **dict(zip(VIEWS, full[j]))))
                for start, row in enumerate(tape):
                    records.append(dict(path, start=start, primary=start in report["starts"],
                                        **dict(zip([*VIEWS, "floor", "vertex"], row))))
    return finish(out, validate(audit), dict(zip(TABLES, (records, paths))))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    result = run(args.base, args.out)
    if args.publish:
        write_json(OUT, result)
