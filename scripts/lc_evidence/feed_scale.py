"""Does fitting ratios at market-scale volatility exhaust the linear free inventory?

Only the local LEVEL reconstruction is tested. Positivity of an exponentiated
variable does not prove a local derivative is accurate at these scales.
"""
import argparse
from pathlib import Path

import numpy as np

from . import feed_staging as st
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory, read, require,
                     write_json)

ff, fr, qa = st.ff, st.fr, st.qa
OUT = VERIFY / "lc_evidence_feed_scale_20261223.json"
FILES = [*st.FILES, st.OUT, Path(__file__).resolve()]
PLAN = dict(windows=qa.PERIODS, session=10, first_month="2024-06",
            labels=ff.TYPES + [f"stage/{lead}/{n}" for lead, n in st.SC],
            targets=ff.SETS["routes"], measures=["rms", "range_bound"], tolerance=[0., .05],
            note="Expected centered price variance equals the sample variance in each window. "
                 "Allow any independent signed message weights and unrestricted hedging. "
                 "Inventory is the linear level change divided by its steady level. No estimation.")


def price_scale(base, source):
    bridge = qa.bridge
    price, _, physical = bridge.load(base, base/"排产时点_20261220/库存口径/正式",
                                     bridge.tp.validate(read(bridge.tp.OUT)))
    var = {}
    for w, (lo, hi) in qa.PERIODS.items():
        n = hi - lo
        p = np.diff(price[5:6 + n, PLAN["session"] - 1])
        q, r = [a[:n] for a in physical[:2]]
        target = source["sessions"][w]["common_last"][-1]
        m = np.cov([p, q, r], ddof=1)
        for i, x in zip(PLAN["targets"], [m[1, 1], m[0, 1], m[2, 2]], strict=True):
            close(x / m[0, 0], target[i], 1.e-10)
        var[w] = float(m[0, 0])
    return var


def weights(y, hi):
    # Last current date is hi-1. All signed arrivals, from date 0, can contribute.
    x = y[:hi]
    return {"rms": np.square(x).sum(0).tolist(),
            "range_bound": np.square(np.abs(x).sum(0)).tolist()}


def constraints(g, target, tol):
    diff = ff.rows(g, target, PLAN["targets"])
    return np.vstack([diff, -diff]), np.full(6, tol), np.ones((1, len(g))), np.ones(1)


def window(record, g, target, var, new, screen):
    if new:
        record["floors"] = {}
    for tol in PLAN["tolerance"]:
        label = str(tol)
        prob0 = ff.assembled(ff.rows(g, target, PLAN["targets"]), np.zeros((3, len(g))), np.ones(len(g)), None)
        ff.assess(screen, *prob0)
        if screen["value"] > tol + 1.e-8:
            if new:
                record["floors"][label] = None
            require(record["floors"][label] is None, "Excluded by unrestricted test")
            continue
        if new:
            record["floors"][label] = {}
        items = record["floors"][label]
        for key in PLAN["measures"]:
            c = var * np.asarray(record["terms"][key]) / g[:, 0]
            prob = c, *constraints(g, target, tol)
            if new:
                items[key] = ff.result(*prob)
            x, gap = ff.assess(items[key], *prob)
            val = items[key]["value"]
            require(val > 0 and gap < 2.e-8, "Bound not verified")
            # A fixed feasible x provides an upper bound on the actual signed support minimum.
            attained = np.sqrt(c * np.maximum(x, 0.)).sum() if key == "range_bound" else np.sqrt(val)
            extra = dict(ratio=float(np.sqrt(val)), upper=float(attained), ceiling=float(np.sqrt(var / val)))
            if key == "rms":
                extra["negative_probability_floor"] = (max(0., 1. - 1. / val)**2) / 6
            if new:
                items[key].update(extra)
            for k, u in extra.items():
                close(items[key][k], u, 1.e-10)
        require(items["rms"]["value"] <= items["range_bound"]["value"] + 1.e-9, "Support")
    if record["floors"]["0.0"] is None:
        return
    for key in PLAN["measures"]:
        require(record["floors"]["0.0"][key]["value"] >= record["floors"]["0.05"][key]["value"] - 1.e-8,
                "Nested moments")


def data(key, w, ref, stock, src):
    g, t = ff.prepare(w, key, stock, src)
    return np.vstack([g, ref["cases"][key]["windows"][w]["moments"]]), t


def validate(v):
    check_hashes(v, FILES)
    ref = read(st.OUT)
    check_hashes(ref, st.FILES)
    stock, src, _ = ff.sources()
    require(v["plan"] == PLAN and list(v["cases"]) == list(fr.CASES) and
            list(v["price_variance"]) == list(qa.PERIODS), "Scope")
    for key, r in v["cases"].items():
        require(0 < r["free_over_q"] < 1 and list(r["windows"]) == list(qa.PERIODS), "Anchor and horizon")
        for w, win in r["windows"].items():
            g, t = data(key, w, ref, stock, src)
            var = v["price_variance"][w]
            a, b = (np.array(win["terms"][k]) for k in PLAN["measures"])
            require(len(a) == len(b) == len(PLAN["labels"]) == 99 and (a >= 0).all()
                    and (b + 1.e-13 >= a).all() and var > 0, "Physical dimensions")
            window(win, g, t, var, False, ref["cases"][key]["windows"][w]["bounds"]["routes"]["free"])
    return v


def run(base, out):
    private_directory(out)
    ref = read(st.OUT)
    check_hashes(ref, st.FILES)
    stock, src, _ = ff.sources()
    var = price_scale(base, stock)
    v = dict(sha256_lf=fingerprints(FILES), plan=PLAN, price_variance=var, cases={})
    log = []
    for key, args in fr.CASES.items():
        a = fr.fa.Access(*args)
        _, y = fr.solve(a, fr.derivatives(a), fr.forcing())
        response = np.array(ref["cases"][key]["responses"]).transpose(1, 0, 2)
        X = np.column_stack([np.delete(y[:, :, fr.fa.LABELS.index("inv")], 3, axis=1),
                             response[:, :, fr.POINTS.index("inv")]])
        item = v["cases"][key] = dict(free_over_q=float(a.m.c0.inventory / a.m.c0.q), windows={})
        for w, (lo, hi) in qa.PERIODS.items():
            g, t = data(key, w, ref, stock, src)
            r = item["windows"][w] = dict(terms=weights(X, hi))
            window(r, g, t, var[w], True, ref["cases"][key]["windows"][w]["bounds"]["routes"]["free"])
            for tol, pair in r["floors"].items():
                log.append(dict(key=key, window=w, tolerance=tol, **{k: pair[k]["ratio"] if pair else None for k in PLAN["measures"]}))
        print(key, log[-2], flush=True)
    return finish(out, validate(v), {"minimum.csv": log})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    report = run(args.base, args.out)
    if args.publish:
        write_json(OUT, report)
