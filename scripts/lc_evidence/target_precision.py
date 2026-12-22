"""Paired-date checks of empirical targets and 495 already archived linear responses."""
import argparse
from pathlib import Path

import numpy as np

from . import marginal_timing as mt
from . import target_precision_calendar as tc
from . import target_precision_math as tm
from . import target_precision_followup as follow
from . import target_precision_legs as legs
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, months,
                     private_directory, read, require, write_json)

PLAN = tm.PLAN
OUT = VERIFY / "lc_evidence_target_precision_20261223.json"
FILES = list(dict.fromkeys([*mt.FILES, mt.OUT, *tc.FILES, *follow.FILES, *legs.FILES, tm.SPEC,
                            Path(tm.__file__).resolve(), Path(__file__).resolve()]))
TOTAL = 495


def spans(x):
    return [float(np.min(x)), float(np.max(x))]


def summarize(stats, keep):
    return {k: spans(x[keep]) for k, x in stats.items()}


def collapse(stats, labels):
    a = np.array([w for w, _ in labels])
    return dict(fixed={k: float(v[0]) for k, v in stats.items()},
                **{"cut"+str(w): summarize(stats, a == w) for w in PLAN["delete_levels"]})


def full_chain(data, snapshots):
    labels = [(0, 0)]
    mm = [np.ones(20, bool)]
    for w in PLAN["delete_levels"]:
        left, keep = tm.cut_masks(20, w, lag=1)
        labels.extend((w, int(x)) for x in left)
        mm.extend(keep)
    mm = np.array(mm)
    r = tm.solid(tm.associations(data, mm, tc.END_PAIRS))
    r["split_gap"] = r["prior"] - r["rest"]
    # gap sensitivities use the identical masks for both correlations.
    chain = collapse(r, labels)
    chain["blocks5"] = tm.enumerate_blocks(data, 20, 5, tc.END_PAIRS)
    chain["covariance"] = {}
    for k, g, earlier in [("now", "p", "pre"), ("future", "y", "post")]:
        b, x, short = [data[j] for j in ["b", g, earlier]]
        den = np.std(b, ddof=1)*np.std(x, ddof=1)
        left = np.cov(b, short)[0, 1]/den
        right = np.cov(b, x-short)[0, 1]/den
        close(left+right, chain["fixed"][k], 1.e-12)
        chain["covariance"][k] = [float(left), float(right)]
    chain["weekly"] = {}
    for key, sample in snapshots.items():
        def value(k):
            return np.array([r[k] for r in sample])
        nominal = {name: np.diff(np.log(value(k))) for name, k in
                   [("p", "spot"), ("q", "q"), ("s", "stock"), ("rel", "relative")]}
        nominal.update(b=np.log(value("f")/value("spot"))[1:],
                       y=np.log(value("future")/value("spot"))[1:])
        age = value("age")
        acceptable = age <= 7
        valid = (acceptable[1:] & acceptable[:-1])
        v = tm.solid(tm.associations(nominal, mm, tc.SNAP_PAIRS))
        out = chain["weekly"][key] = collapse(v, labels)
        out.update(max_age=int(age.max()), ties=int((age == 0).sum()),
                   stale=int((~acceptable).sum()), fresh_n=int(valid.sum()))
        sub = tm.solid(tm.associations(nominal, valid[None], tc.SNAP_PAIRS))
        out["fresh"] = {k: v.item() for k, v in sub.items()}
    return chain


def drift(tab):
    """Follow-up split at the first common origin, not chosen by maximizing a statistic."""
    times = months("2023-01", "2025-08")
    def level(key):
        return np.array([float(tab[t][key]) for t in times])
    p = np.diff(np.log(level("monthly_spot")/level("cpi")))
    q = np.diff(np.log(level("sc_t")+level("mica_t")+level("salt_t")))
    rel = np.diff(np.log(level("mica_t")/level("sc_t")))
    x = dict(pq=(p, q), rise=(p, rel), output=(q, rel))
    def contrast(a, b, cut):
        a, b = a-a.mean(), b-b.mean()
        den = np.linalg.norm(a)*np.linalg.norm(b)
        ans = []
        for u, v in [(a[:cut], b[:cut]), (a[cut:], b[cut:])]:
            ans.append(float((u-u.mean())@(v-v.mean())/den))
        mix = float((a[:cut].sum()*b[:cut].mean()+a[cut:].sum()*b[cut:].mean())/den)
        value = float(a@b/den)
        close(sum(ans)+mix, value, 1.e-11)
        return dict(within=ans, between=mix, full=value,
                    first=float(np.corrcoef(a[:cut], b[:cut])[0, 1]),
                    second=float(np.corrcoef(a[cut:], b[cut:])[0, 1]))
    result = {}
    for name, start, cut, stop in [("original", 0, 16, 27), ("extended", 16, 27, 31),
                                    ("all_to_aug", 0, 16, 31)]:
        result[name] = {k: contrast(a[start:stop], b[start:stop], cut-start) for k, (a, b) in x.items()}
    return result


def case_grid():
    grid = {}
    for name, endpoints in PLAN["joint"].items():
        dates = months(*endpoints)
        rows = np.array([tm.PANEL.index(t) for t in dates])
        require(list(rows) == list(range(53, 53+len(dates))), "Common indices")
        labels, keep = tm.slices(len(dates))
        grid[name] = dict(dates=dates, rows=rows, labels=labels, keep=keep, model=[], ceilings=[])
    return grid


def models(root, source, grid, gaps):
    require(len(tm.PANEL) == 69 and tm.PANEL[48] == "2024-01", "History origin")
    signs, signature = follow.draws()
    logs, frequencies = [], []
    worst = 0.
    for name in mt.mn.PLAN["names"]:
        path = root/"消息批次A"/name
        v, tape = mt.mw.load(path)
        group = source["cases"][name]
        require(v["name"] == name and digest(path/"audit.json") == group["files"][0]
                and len(tape) == 99 and all(group["supported"]), "Unmatched archive")
        for j, x in enumerate(tape):
            # First reconstruct all ten legacy metrics on the original uneven dates.
            ref = mt.mw.score(v["experiments"][j]["score"])
            qry = dict(zip(mt.PLAN["keys"], group["metrics"][j], strict=True))
            checked = mt.mw.compute({k: g.reshape(1, -1) for k, g in mt.mw.panels(x).items()})[0]
            worst = max(worst, np.max(abs(checked-ref)),
                        np.max(abs(checked-[qry[k] for k in mt.mw.METRICS])))
            for tag, z in grid.items():
                mat = tm.kernels(x, z["rows"])
                stats, caps = tm.model_terms(mat, z["keep"])
                # Independent direct centering of the full common window.
                terms = {k: (g-g.mean(0)).ravel() for k, g in mat.items()}
                for key, (a, b) in tm.PAIRS.items():
                    u, w = terms[a], terms[b]
                    check = u@w/(np.linalg.norm(u)*np.linalg.norm(w))
                    worst = max(worst, abs(stats[key][0]-check))
                if tag == "extended":
                    frequencies.append(follow.one(mat, signs, gaps))
                z["model"].append(stats)
                z["ceilings"].append(caps)
                logs.append(dict(name=name, case=j, calendar=tag,
                                 **{k: a[0] for k, a in stats.items()},
                                 **{"cap_"+k: a[0] for k, a in caps.items()}))
    close(worst, 0., 1.e-9)
    require(len(logs) == TOTAL*len(grid), "Response count")
    record = follow.distribution(frequencies)
    record["signs_sha256"] = signature
    for j, row in enumerate(logs):
        freq = frequencies[j//2][row["calendar"]]
        for seed, v in zip(follow.PLAN["seeds"], freq, strict=True):
            row.update({k+"_"+str(seed): int(t) for k, t in zip(record["columns"], v, strict=True)})
    return logs, float(worst), record


def competition(evidence, model):
    """Inventory envelope and price-spread level check. No matching across masks."""
    x = evidence["common_last"]["now"]
    cond = model["now"] >= x[:, None]
    r = dict(above_now=cond.sum(1))
    for tag, keys in [("dated", PLAN["no_lead"]), ("all", PLAN["surveys"])]:
        stocks = np.array([evidence[k]["ps"] for k in keys])
        accept = ((model["ps"] >= stocks.min(0)[:, None]) &
                  (model["ps"] <= stocks.max(0)[:, None]))
        r["ps_"+tag] = accept.sum(1)
        r["joint_"+tag] = (accept & cond).sum(1)
    return r


def investigate(z, panel, tag):
    dates, labels, masks = z["dates"], z["labels"], z["keep"]
    def stack(field):
        return {k: np.column_stack([d[k] for d in z[field]]) for k in z[field][0]}
    model = stack("model")
    caps = {k: a.max(1) for k, a in stack("ceilings").items()}
    totals = {k: a.sum(1) for k, a in tm.flags(model).items()}
    run = dict(n=len(dates), model=collapse(totals, labels), clocks={},
               model_ranges={k: spans(v[0]) for k, v in model.items()})
    cuts = []
    base = tm.PANEL.index(dates[0])
    for clock in PLAN["clocks"]:
        obs = {}
        view = run["clocks"][clock] = dict(sources={})
        for name in PLAN["surveys"]:
            a = panel(dates, clock, name)
            data = tm.solid(tm.associations(a, masks))
            obs[name] = data
            # Cross-check fixed and every level deletion directly from the retained indices.
            for metric, (u, v) in tm.PAIRS.items():
                for mask, result in zip(masks, data[metric], strict=True):
                    close(float(np.corrcoef(a[u][mask], a[v][mask])[0, 1]), result, 1.e-11)
            out = view["sources"][name] = collapse(data, labels)
            if str(len(dates)) in PLAN["blocks"]:
                out["blocks"] = {str(m): tm.enumerate_blocks(a, len(dates), m)
                                 for m in PLAN["blocks"][str(len(dates))]}
            for j, (width, start) in enumerate(labels):
                cuts.append(dict(calendar=tag, clock=clock, source=name, width=width,
                                 begin=tm.PANEL[base+start] if width else "",
                                 n=int(masks[j].sum()), **{k: v[j] for k, v in data.items()}))
        points = competition(obs, model)
        view["compare"] = collapse(points, labels)
        a = panel(dates, clock, "common_last")
        minimum = {}
        for k in tm.SCALES:
            measure = np.array([a[k][mask].std(ddof=1) for mask in masks])
            minimum[k] = measure/caps[k]
        view["scale_ratio"] = collapse(minimum, labels)
        for width in PLAN["delete_levels"]:
            active = np.array([w == width for w, _ in labels])
            for k, v in points.items():
                view["compare"].setdefault("nonempty"+str(width), {})[k] = int((v[active] > 0).sum())
    return run, cuts


def check_blocks(v, n, length):
    expected = (n-length+1)**(n//length)
    require(v["draws"] == expected and 0 <= v["complete"] <= expected
            and 0 <= v["positive_gap"] <= expected, "Draws")
    for val in v["percentiles"].values():
        q = val["values"]
        require(v["complete"] <= val["valid"] <= expected and len(q) == 3 and
                -2. <= q[0] <= q[1] <= q[2] <= 2., "Block rank")
    counts = v["counts"]
    if counts:
        require(list(counts) == tm.MASKS and 0 <= counts["all"] <= min(counts.values())
                and max(counts.values()) <= expected and counts["ordered"] == v["positive_gap"],
                "Paired signs")


def check_stats(v, labels, limit=1.):
    require(list(v["fixed"]) == labels, "Columns")
    for k, f in v["fixed"].items():
        domain = 2. if k in ("gap", "split_gap") else limit
        require(abs(f) <= domain, "Coefficient")
        for width in PLAN["delete_levels"]:
            a, b = v["cut"+str(width)][k]
            require(-domain <= a <= b <= domain, "Influence")


def validate(v):
    check_hashes(v, FILES)
    require(v["plan"] == PLAN and v["designs"] == TOTAL and v["crosscheck"] < 1.e-9
            and v["release_count"] == 20 and v["lead_labels"] == {"common_last": 0, "common_nearest": 5},
            "Scope")
    r = v["tenth"]
    check_stats(r, [*tc.END_PAIRS, "gap", "split_gap"])
    close(r["fixed"]["prior"]-r["fixed"]["rest"], r["fixed"]["split_gap"])
    check_blocks(r["blocks5"], 20, 5)
    for k in ["now", "future"]:
        close(sum(r["covariance"][k]), r["fixed"][k], 1.e-11)
    for k in ("prior", "inclusive"):
        z = r["weekly"][k]
        check_stats(z, [*tc.SNAP_PAIRS, "gap"])
        require(2 <= z["fresh_n"] <= 20 and z["stale"] <= 20 and z["max_age"] >= 0
                and (k == "inclusive" or z["ties"] == 0), "Weekly cutoff")
    for tag, dates in PLAN["joint"].items():
        w = v["joint"][tag]
        n = len(months(*dates))
        require(w["n"] == n and list(w["clocks"]) == PLAN["clocks"], "Overlap")
        check_stats(w["model"], tm.MASKS, TOTAL)
        for clock, summary in w["clocks"].items():
            check_stats(summary["compare"], ["above_now", "ps_dated", "joint_dated", "ps_all", "joint_all"], TOTAL)
            a = summary["compare"]["fixed"]
            require(0 <= a["joint_dated"] <= a["joint_all"] <= min(a["ps_all"], a["above_now"]) and
                    a["joint_dated"] <= a["ps_dated"] <= a["ps_all"], "Envelope")
            require(list(summary["scale_ratio"]["fixed"]) == tm.SCALES, "Scale fields")
            for width in PLAN["delete_levels"]:
                for key, bound in summary["scale_ratio"]["cut"+str(width)].items():
                    require(0 < bound[0] <= bound[1] and np.isfinite(bound[1]), "Scale check")
            require(list(summary["sources"]) == PLAN["surveys"], "Survey coverage")
            for q, src in summary["sources"].items():
                check_stats(src, PLAN["joint_pairs"])
                s = src["fixed"]
                close(s["gap"], s["now"]-s["future"])
                l = w["clocks"]["monthly"]["sources"]["common_last"]["fixed"]
                for k in ("now", "future", "output"):
                    close(s[k], l[k])
                if clock == "monthly":
                    split = v["segments"]["original" if tag == "core" else "extended"]
                    for k in ("pq", "rise", "output"):
                        close(s[k], split[k]["second" if tag == "core" else "full"])
                for j in PLAN["blocks"].get(str(n), []):
                    check_blocks(src["blocks"][str(j)], n, j)
    extra = v["additional"]
    close(extra["replay"]["monthly"]["corr"], r["fixed"]["flash_error"])
    for series in ("monthly", "daily"):
        a = extra["replay"][series]
        require(a["n"] == 11 and a["first"] < a["last"], "Flash replay")
        for key, b in [("over_mean", "average_mae"), ("over_zero", "raw_mae")]:
            close(a[b]-a["mae"], a[key]["absolute"], 1.e-11)
    for name, sel in extra["timing"].items():
        for key, val in sel.items():
            close(sum(val["terms"].values()), val["ending"], 1.e-11)
            close(val["earlier"], r["weekly"][name]["fresh" if key == "fresh" else "fixed"]["now"])
    clock, paired = extra["rotation"], extra["legs"]
    require(clock["plan"] == read(follow.CLOCK) and len(clock["fixed"]) == 10 and
            paired["plan"] == read(legs.SPEC) and paired["matched"] + len(paired["missing"]) == 200,
            "Alternative dates")
    for k in ["prior", "inclusive"]:
        require(len(clock["rotated"][k]) == 21, "Calendar rotation")
        for j, name in enumerate(["now", "future", "gap"]):
            close(clock["rotated"][k][0]["full"][j], r["weekly"][k]["fixed"][name])
            close(clock["fixed"][9]["full"][j], r["fixed"][name])
    count = 0
    for day, datum in enumerate(clock["fixed"], 1):
        z = paired["sessions"][str(day)]
        count += z["available"]["n"]
        require(z["balanced"]["n"] == paired["balanced"] <= z["available"]["n"], "Overlaps")
        for sample in z.values():
            full = sample["full"]
            close(full["near_part"]+full["calendar_part"], full["now"])
            require(("early" in full) == (day < 10), "No second interval on expiry")
        if day <= 7:
            require(z["available"]["n"] == 20, "Incomplete days")
            close(z["available"]["full"]["now"], datum["full"][0])
            close(z["available"]["full"]["finish"], datum["full"][1])
    require(count == paired["matched"], "Pair count")
    accruing = 0.
    for day in range(1, 8):
        row = extra["terminal"][str(day)]
        require(row["n"] == 19 and accruing <= row["accrued"] <= 1. and
                max(map(abs, row["correlations"].values())) <= 1., "VWAP overlap")
        accruing = row["accrued"]
    sim = v["simulation"]
    require(sim["plan"] == follow.PLAN and len(sim["signs_sha256"]) == 64, "Draws")
    for label in PLAN["joint"]:
        record = sim["results"][label]
        for key in ["low", "median", "high", "nonempty"]:
            q = np.array(record[key])
            require(q.shape == (3,) and q.min() >= 0 and q.max() <= 2*follow.PLAN["draws"]
                    and q[2] <= min(q[:2]), "Simulation counts")
        require(np.all(np.array(record["low"]) <= record["median"]) and
                np.all(np.array(record["median"]) <= record["high"]), "Count order")
    for s in v["segments"].values():
        for x in s.values():
            close(sum(x["within"])+x["between"], x["full"])
    return v


def run(base, e, d, root, out, terminal=None):
    private_directory(out)
    benchmark = mt.validate(read(mt.OUT))
    tab, groups, panel, assigned = tc.read_inputs(base, e, d, benchmark["market"])
    data, snapshots, logs = tc.calendar(base, tab, groups)
    grid = case_grid()
    extra, replay = follow.extra_checks(data, snapshots, logs)
    extra["rotation"] = follow.rotations(base, logs)
    extra["legs"], pairs = legs.collect(base, logs)
    extra["terminal"] = legs.settlement(terminal or root/"合约终值_B", pairs)
    gaps = {}
    for tag, z in grid.items():
        a = panel(z["dates"], "tenth", "common_last")
        gaps[tag] = float(tm.associations(a, z["keep"][:1])["gap"][0])
    trace, err, sim = models(root, benchmark, grid, gaps)
    result = dict(plan=PLAN, sha256_lf=fingerprints(FILES), designs=TOTAL, crosscheck=err,
                  additional=extra, simulation=sim, release_count=len(data["p"]), lead_labels=assigned,
                  tenth=full_chain(data, snapshots), segments=drift(tab), joint={})
    drops = []
    for tag, z in grid.items():
        result["joint"][tag], details = investigate(z, panel, tag)
        drops.extend(details)
    return finish(out, validate(result), {"legs.csv": pairs, "replay.csv": replay, "clock.csv": logs, "moments.csv": trace, "cuts.csv": drops})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ("base", "e", "d", "root", "out"):
        cli.add_argument("--"+key, type=Path)
    cli.add_argument("--terminal", type=Path)
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    if any([args.base, args.e, args.d, args.root, args.out, args.terminal, args.publish]):
        require(all([args.base, args.e, args.d, args.root, args.out]), "All paths required")
        report = run(args.base, args.e, args.d, args.root, args.out, args.terminal)
        if args.publish:
            write_json(OUT, report)
        print("Matched calendars reconstructed in private directory")
    else:
        validate(read(OUT))
        print("Public record and hashes checked; no raw source or response archive replay")
