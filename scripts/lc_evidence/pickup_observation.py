"""Changing title by order vintage and survey recognition by dispatch cohort, on saved policies."""
import argparse
from calendar import monthrange
from datetime import date
from itertools import product
from pathlib import Path

import numpy as np

from . import feed_common as scales, long_market as lm, title_scope as ts
from .record import (VERIFY, check_hashes, digest, fingerprints, private_directory,
                     read, require, rows, write_json)

mj = lm.mj
OUT = VERIFY/"lc_evidence_pickup_observation_20261224.json"
FILES = list(dict.fromkeys([*lm.FILES, lm.OUT, *ts.FILES, ts.OUT, scales.OUT, Path(__file__).resolve()]))
DATES = mj.DATES[:16]
LENGTHS = [monthrange(*map(int, z.split("-")))[1] for z in DATES]
# The peer's longest post-dispatch lag is a sensitivity point, not an industry maximum.
PLAN = dict(months=DATES, days=LENGTHS, groups=lm.PLAN["groups"], variables=[*mj.METRICS, "mean_stock_output", "partial_ib_pq_days"],
            starts={k: lm.STARTS[k] for k in ("early_fixed", "late_fixed", "rolling")},
            guard=1.e-9, caps=[7, 18, 23], all_shipments=["client", "seller", "all"],
            scales=["common_last", "monthly"], survival=.99, early=.25, client=.5, second=.25,
            scope="Observation only. No second physical sale, delayed use, pickup calibration or refit.")


def lag_source(base):
    """Use the already-audited, cross-file order lots once, regardless of revenue month."""
    prior = read(ts.OUT)
    check_hashes(prior, ts.FILES)
    lines = rows(base/"高库存持续降载_20261223/货权核对A/orders.csv",
                 prior["local_sha256"]["orders.csv"])
    days = [(date.fromisoformat(r["accept"])-date.fromisoformat(r["send"])).days for r in lines]
    tons = [int(r["tonnes"]) for r in lines]
    avg = float(np.average(days, weights=tons))
    published = prior["company"]["orders"]
    require(len(lines) == published["rows"] == 16 and sum(tons) == published["tonnes"] == 1050
            and [min(days), max(days)] == published["accept_interval"] == [0, 7]
            and avg == published["weighted"], "Independent lot reconciliation")
    return avg


def ledger(z, x, previous):
    """Blocks refer to physical stocks and today's separate *exit* register, never two sales."""
    a, eta, client, second = (PLAN[k] for k in ("survival", "early", "client", "second"))
    q, i, s = (z[k] for k in ("q", "inv", "physical"))
    old, due, previous_i = x[..., 5], x[..., 19], x[..., 18]
    e = s-i
    by_old = eta*second*old/a
    by_new = e-by_old
    dispatched = q+a*previous_i+eta*due-s
    spot = dispatched-due
    # Previous state is required even for the first observation at t=20.
    tests = [due-(1-second)*old-second*previous,
             by_new[:, :-1]-eta*(1-second)*old[:, 1:]/a,
             a*e[:, :-1]-eta*due[:, 1:],
             q[:, 1:]+a*s[:, :-1]-s[:, 1:]-dispatched[:, 1:]]
    err = float(max(np.abs(v).max() for v in tests))
    data = dict(i=i, new=by_new, old=by_old, client=client*due,
                merchant=(1-client)*due, spot_issue=spot, exits=dispatched)
    require(err < 1.e-11 and np.isfinite(list(data.values())).all() and
            min(v.min() for v in data.values()) > 0., "Dispatch and order identity")
    return data, err


def batches(root, key, prior, m, policy):
    data, bad = lm.source_rows(root, key, prior)
    z, audit = lm.reconstruct(m, policy, data)
    x = np.asarray([r["x"] for r in data]).reshape(100, 16, -1).transpose(1, 0, 2)
    # x[19] is today's due. For t=20 read t=19's original lagged commitment.
    import gzip
    import json
    with gzip.open(root/("宽域检查"+key)/"nodes.jsonl.gz", "rt", encoding="utf8") as stream:
        lag = [r["result"]["x"][5] for r in map(json.loads, stream)
               if r["tag"] == "paths" and r["t"] == 19]
    require(len(lag) == 16, "Pre-window orders")
    z2, audit["lots"] = ledger(z, x, np.column_stack((lag, x[:, :-1, 5])))
    require(not set(z).intersection(z2), 'Independent fields')
    return dict(z, **z2), bad, audit


def certificate(frame, blocks):
    """Bound partial correlation for the full continuous box via a log Jensen remainder."""
    i, *vary = blocks
    vertices = np.stack([sum((w*v for w, v in zip(corner, vary)), start=i)
                         for corner in product((0., 1.), repeat=len(vary))], axis=2)
    require(np.isfinite(vertices).all() and vertices.min() > 0., "Positive corners")
    scaled = vertices/vertices.mean(axis=1, keepdims=True)
    # After mean normalisation any mixture is still a convex combination, with new fixed weights.
    gap = (np.ptp(scaled, axis=2)/scaled.min(axis=2))**2/8.
    diff_error = np.linalg.norm(np.maximum(gap[:, 1:], gap[:, :-1]), axis=1)
    b, v = mj.residual_pair(frame, np.diff(np.log(scaled), axis=1))
    n = np.linalg.norm(v, axis=1)
    dot = (v*b).sum(axis=1)
    min_corr = (dot/n).min(axis=1)
    # For any convex combination, sum(w_j ||Rj||) is at least min ||Rj||.
    # Residualisation cannot increase the remainder. Discard a non-positive certificate.
    e = diff_error/n.min(axis=1)
    bound = np.where(min_corr > e, (min_corr-e)/(1.+e), -1.)
    return bound, min_corr


def windows(x):
    """Original path major order, t=20..104 inclusive. The calendar restarts in each comparison."""
    return np.lib.stride_tricks.sliding_window_view(x, 16, axis=1).reshape(-1, 16)


def views(w, avg):
    i, current, old = (w[k] for k in ("i", "new", "old"))
    half = i+.5*(current+old)
    yield "half", half
    yield "physical", w["physical"]
    yield "old_only", i+old
    yield "new_only", i+current
    # Compare an administrative ledger that still includes all pre-delivery stock.
    # The client and seller lines are mutually exclusive. Only one row enters each profile.
    for label, issued in [("client", w["client"]), ("seller", w["merchant"]+w["spot_issue"]),
                          ("all", w["exits"])]:
        for clock, days in [("flat", 30.), ("calendar", np.array(LENGTHS))]:
            for kind, lag in [("peer", avg), ("week", 7.)]:
                yield f"{label}_{clock}_{kind}", w["physical"]+issued*lag/days


def net_days(frame):
    """Add changes of log month length on both sides after noticing a calendar discrepancy."""
    days = np.broadcast_to(np.diff(np.log(LENGTHS))[None, :, None], frame[:, :, :1].shape)
    d = np.concatenate((np.ones_like(days), frame[:, :, :2], days), axis=2)
    qr, r = np.linalg.qr(d)
    require(np.linalg.cond(r).max() < 1.e8, "Non-collinear calendar")
    y = frame[:, :, 2:]
    u = y-qr@(qr.swapaxes(1, 2)@y)
    sd = np.linalg.norm(u, axis=1, keepdims=True)
    require(sd.min() > 1.e-10, "Residual variation")
    u /= sd
    return (u[:, :, 0]*u[:, :, 1]).sum(axis=1)


def stats(w, avg):
    frame = mj.model(w, .5)
    title = [w["i"], w["old"], w["new"]]
    bounds = {"title": certificate(frame, title),
              "flat_week": certificate(frame, [*title, *[7.*w[k]/30. for k in ("client", "merchant", "spot_issue")]])}
    data = {}
    for name, stock in views(w, avg):
        frame[:, :, 2] = np.diff(np.log(stock))
        data[name] = np.column_stack([mj.profiles(frame), (stock/w["q"]).mean(axis=1), net_days(frame)])
    # Pointwise upper envelope if duration and inclusion can change freely by month and by lot.
    # At most d/n of uniform daily exits can remain pending at the close of an n-day month.
    max_ratio = np.stack([((w["physical"]+w["exits"]*d/LENGTHS)/w["q"]).mean(1)
                          for d in PLAN["caps"]], axis=1)
    return data, bounds, max_ratio


def panel(base):
    obs, _, _, _ = mj.observations(base, base/"夜间推进_20261223")
    y = mj.profiles(obs[:, :15])
    np.testing.assert_allclose(y[:, 6], read(mj.OUT)["windows"]["matched"]["observed"],
                               rtol=0., atol=1.e-11)
    sizes = scales.scale(base)
    require(sizes == read(scales.OUT)["sizes"] and list(sizes) == PLAN["scales"], "Own production scale")
    return dict(low=y.min(axis=0).tolist(), high=y.max(axis=0).tolist(),
                net_days=mj.describe(net_days(obs[:, :15])),
                scale=[sizes[k]["mean"] for k in PLAN["scales"]])


def selected(starts):
    return (np.arange(16)[:, None]*85+np.asarray(starts)[None, :]-20).ravel()


def describe(metrics, bounds, ceilings, bad, starts, observed):
    idx = selected(starts)
    lo, hi = np.array(observed["low"]), np.array(observed["high"])
    group = dict(n=len(idx), failure=lm.flags(bad, starts), views={}, bounds={},
                 max_ratio=ceilings[idx].max(0).tolist())
    # These ceilings are linear through day 23. All inferred floors must be below 28.
    daily = (ceilings[idx, 2]-ceilings[idx, 0])/16.
    shifts = 7.+(np.asarray(observed["scale"])[None, :]-ceilings[idx, :1])/daily[:, None]
    require(daily.min() > 0. and shifts.min() > 0. and shifts.max() < min(LENGTHS), "Within-month bound")
    group["necessary_days"] = shifts.min(axis=0).tolist()
    low, _, high = observed["net_days"]
    for k, entries in metrics.items():
        x = entries[idx]
        valid = (x[:, :11] >= lo) & (x[:, :11] <= hi)
        full = valid[:, 6] & valid[:, 1] & valid[:, 5]
        group["views"][k] = dict(median=np.median(x, axis=0).tolist(),
                                  partial=int(valid[:, 6].sum()), joint_ib_pi=int(full.sum()),
                                  negative_pi=int((x[:, 1] < 0.).sum()), inside_pi=int(valid[:, 1].sum()),
                                  negative_pi_scale=int(((x[:, 1] < 0.) & (x[:, 11] >= min(observed["scale"]))).sum()),
                                  net_days=int(((x[:, 12] >= low) & (x[:, 12] <= high)).sum()),
                                  partial_qb=int((valid[:, 6] & valid[:, 4]).sum()),
                                  all_stock=int((full & valid[:, 3] & valid[:, 9]).sum()),
                                  max_sd=float(x[:, 9].max()))
    for name, (bound, corner) in bounds.items():
        group["bounds"][name] = dict(minimum=float(bound[idx].min()),
                                     min_corner=float(corner[idx].min()),
                                     above=int((bound[idx] > hi[6]+PLAN["guard"]).sum()))
    return group


def validate(v):
    check_hashes(v, FILES)
    prev = lm.validate(read(lm.OUT))
    require(v["plan"] == PLAN and v["estimation_ready"] is False and
            list(v["batches"]) == PLAN["groups"] and
            v["days"] == read(ts.OUT)["company"]["orders"]["weighted"] and
            [v["obs"][k][6] for k in ("low", "high")] == prev["bounds"]["partial"] and
            v["obs"]["scale"] == [read(scales.OUT)["sizes"][k]["mean"] for k in PLAN["scales"]],
            "Sources, levels and shocks")
    for name, data in v["batches"].items():
        past = prev["groups"][name]
        require(max(data["replay"].values()) < 1.e-11, "Replay")
        for key, starts in PLAN["starts"].items():
            result = data[key]
            n = len(starts)*16
            require(result["n"] == n and result["failure"] == past[key]["failure"] and
                    sorted(result["max_ratio"]) == result["max_ratio"] and len(result["views"]) == 16 and
                    min(result["necessary_days"]) > 0. and max(result["necessary_days"]) < min(LENGTHS),
                    "All prior failures, ratios and reports")
            for k in ("half", "physical"):
                b = past[key]["views"]["half" if k == "half" else "all"]
                np.testing.assert_allclose(result["views"][k]["median"][:11], b["median"], atol=1.e-11, rtol=0.)
            for item in result["bounds"].values():
                require(-1. <= item["minimum"] <= item["min_corner"]+1.e-10 and
                        0 <= item["above"] <= n, "Mixture bound")
            for item in result["views"].values():
                require(0 <= item["all_stock"] <= item["joint_ib_pi"] <= item["partial"] <= n and
                        0 <= item["partial_qb"] <= item["partial"] and len(item["median"]) == 13 and
                        0 <= item["net_days"] <= n and 0 <= item["negative_pi_scale"] <= item["negative_pi"] <= n and
                        0 <= item["joint_ib_pi"] <= item["inside_pi"] <= n and
                        item["max_sd"] >= item["median"][9] > 0., "Profile scope")
    return v


def run(base, out):
    private_directory(out)
    root = base/"续期联合_20261223"
    prev = lm.validate(read(lm.OUT))
    fit = read(root/"宽域A/fit.json")
    check_hashes(fit, lm.lr.FILES)
    require(fit["rule"] == digest(root/"宽域A/bridge.npz") and
            fit["terminal"] == digest(root/"远期拓展A/fit.json") and
            lm.sources()["paired"]["fit"] == digest(root/"宽域A/fit.json"), "Frozen family")
    require(read(root/"长窗市场A/audit.json") == prev, "Same reports")
    obs, avg = panel(base), lag_source(base)
    m, f = lm.lr.cn.c.load(base/"夜间推进_20261223", mj.main.ROLES["reference"])
    policy = lm.lr.probe.load(m, f, root/"远期拓展A")
    info = dict(plan=PLAN, sha256_lf=fingerprints(FILES), obs=obs, days=avg,
                batches={}, estimation_ready=False, private={})
    for key, prior in lm.sources().items():
        z, bad, audit = batches(root, key, prior, m, policy)
        w = {k: windows(x) for k, x in z.items()}
        values, bounds, ceilings = stats(w, avg)
        batch = info["batches"][key] = dict(replay=audit)
        for k, starts in PLAN["starts"].items():
            batch[k] = describe(values, bounds, ceilings, bad, starts, obs)
        file = out/(key+".npz")
        np.savez_compressed(file, **z, bad=bad, **{"profile_"+k: v for k, v in values.items()},
                            **{"bounds_"+k: np.array(v) for k, v in bounds.items()}, ceilings=ceilings)
        # Fingerprint numerical content; compressed archives can vary with compression libraries.
        from hashlib import sha256
        h = sha256()
        with np.load(file, allow_pickle=False) as archive:
            for k in sorted(archive):
                h.update(k.encode())
                h.update(archive[k].tobytes())
        info["private"][key] = h.hexdigest()
        print(key, batch["rolling"]["bounds"], batch["rolling"]["max_ratio"], flush=True)
    write_json(out/"audit.json", validate(info))
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    report = run(args.base, args.out)
    if args.publish:
        write_json(OUT, report)
