"""Verify private section 138 records without fitting any LP. Uses pairwise differences
for the centered arrays instead of subtracting time averages from impulse histories.
"""
import argparse
from calendar import monthrange
from itertools import combinations
import json
from pathlib import Path
from statistics import correlation, covariance, stdev

import numpy as np

from . import month_sensitivity as ms
from .record import close, read, require, rows

mix, geo = ms.mix, ms.geo


def alternative(raw):
    # Explicitly inject unit innovations by arrival date. Keep the same boundary at t=0.
    g = np.delete(raw, 3, axis=2)
    g[:, :, 3:] *= .01
    x = np.zeros((16, 69, 13, 51))
    for t in range(52, 68):
        x[t-52, :t+1] = g[t::-1]
    p, q = np.diff(x[:, :, 0], axis=0), np.diff(x[:, :, 1], axis=0)
    r = np.diff(x[:, :, 11]-x[:, :, 10], axis=0)
    b = x[1:, :, 4]-x[1:, :, 0]
    pairs = {}
    for i, j in combinations(range(15), 2):
        a, c, d, s = [v[j]-v[i] for v in (p, q, r, b)]
        pairs[i, j] = np.stack([(u*v).sum(axis=0)
                                for u, v in [(a, a), (c, c), (d, d), (a, c), (a, s)]], axis=1)
    out = {}
    for n in [11, 15]:
        for omit in geo.masks(n):
            k = [i for i in range(n) if i not in omit]
            out[n, omit] = sum(pairs[pair] for pair in combinations(k, 2))/(len(k)*(len(k)-1))
    return out


def check_data(data, n, omit, day, flow, row):
    k = [i for i in range(n) if i not in omit]
    p, b = [list(data[f][k, day-1]) for f in ["p", "b"]]
    q, r = [data[f][k] for f in ["q", "r"]]
    days = [monthrange(*map(int, m.split("-")))[1] for m in ms.LEVELS]
    d = [np.log(days[i+1]/days[i]) for i in k]
    if flow != "monthly":
        q = q-d
    hq = stdev(q)/stdev(p)
    for key, expected in dict(p_sd=stdev(p), q_sd=stdev(q), r_sd=stdev(r), days_sd=stdev(d),
                              q_days_cov=covariance(q, d), pq=correlation(p, q), pb=correlation(p, b),
                              pb_beta=covariance(p, b)/stdev(p)**2,
                              Hq=hq, Hr=stdev(r)/stdev(p),
                              latent2=hq*hq-((stdev(d)/stdev(p))**2 if flow == "literal" else 0.)).items():
        close(row[key], expected, 1.e-11)


def keyed(source, audit, file, fields):
    r = rows(source/file, audit["local_sha256"][file])
    idx = {tuple(z[k] for k in fields): z for z in r}
    require(len(r) == len(idx), "Duplicate rows")
    return idx


def parse(row):
    return {k: (v if k in ("mode", "label", "flow") else None if v == "" else
                float(v) if "." in v or "e" in v else int(v)) for k, v in row.items()}


def compare(row, values):
    for k, x in values.items():
        if x is None:
            require(row[k] in ("", None), "Missing value mismatch")
        else:
            close(float(row[k]), x, 1.e-8)


def replay(base, original, source):
    audit = ms.validate(read(source/"audit.json"))
    if ms.OUT.is_file():
        require(audit == read(ms.OUT), "Mismatch with portable audit")
    fields = ["n", "mode", "label"]
    targets = [*fields, "day", "flow"]
    t = keyed(source, audit, "thresholds.csv", [*fields, "case"])
    z = keyed(source, audit, "proofs.csv", [*targets, "case"])
    c = keyed(source, audit, "bands.csv", [*fields, "case"])
    obs = keyed(source, audit, "masks.csv", targets)
    cross = keyed(source, audit, "transfer.csv", targets)
    masks = [parse(v) for v in obs.values()]
    linked = [parse(v) for v in cross.values()]
    for tag, n in ms.WINDOWS.items():
        for flow in ms.FLOWS:
            require(ms.summary(masks, n, flow) == audit["windows"][tag][flow], "Mask summary")
    for flow in ms.FLOWS[:2]:
        require(ms.summary(linked, 15, flow) == audit["transfer"][flow], "Band summary")
    data = ms.observed(base)
    matrices = {name: alternative(raw) for name, raw in mix.archived(original).items()}
    for n in [11, 15]:
        for omit in geo.masks(n):
            label = tuple(str(v) for v in ms.key(n, omit).values())
            h, caps, floors, intervals = {}, [], [], {}
            for name in mix.CASES:
                g = matrices[name][n, omit]
                h[name] = a = g/g[:, 0, None]
                scale = t.pop((*label, name))
                cert = json.loads(scale["cert"])
                caps.append(geo.geom.support_check(a[:, 1], [], [a[:, 3]], cert["cap"])**.5)
                floors.append((-geo.geom.support_check(-a[:, 1], [], [a[:, 4]], cert["floor"]))**.5)
                compare(scale, dict(cap=caps[-1], floor=floors[-1]))
                if n == 15:
                    pair = c.pop((*label, name))
                    short = matrices[name][11, tuple(i for i in omit if i < 11)]
                    bands = json.loads(pair["bands"])
                    for j, k in enumerate(["p", "q", "r"]):
                        ratio = np.sqrt(short[:, j]/g[:, j])
                        close(bands[k][0], min(ratio)-geo.GUARD)
                        close(bands[k][1], max(ratio)+geo.GUARD)
                    for j, k in enumerate(["Hq", "Hr"], 1):
                        w = json.loads(pair["cert"])[k]
                        geo.geom.check_time(short[:, 0], short[:, j], g[:, 0], g[:, j], w["high"])
                        geo.geom.check_time(g[:, 0], g[:, j], short[:, 0], short[:, j], w["inverse"])
                        close(bands[k][1], w["high"]["upper"])
                        close(bands[k][0], 1./w["inverse"]["upper"])
                    intervals[name] = bands
            for day in range(1, 11):
                for flow in ms.FLOWS:
                    key = (*label, str(day), flow)
                    row = parse(obs.pop(key))
                    check_data(data, n, omit, day, flow, row)
                    compare(row, dict(cap=max(caps), floor=min(floors)))
                    stats = []
                    for name in mix.CASES:
                        record = z.pop((*key, name))
                        target = row["latent2"], row["Hr"]**2, row["Hq"]
                        u = geo.verify(h[name], target, json.loads(record["cert"]), row["pq"])
                        compare(record, u)
                        stats.append(u)
                    for field in ms.COMPARE:
                        values = [v[field] for v in stats if v[field] is not None]
                        compare(row, {field: max(values, default=None),
                                      field+"_positive": sum(v > geo.TOL for v in values),
                                      field+"_feasible": len(values)})
                    if n != 15 or flow == "literal":
                        continue
                    a = ms.sample(data, 11, tuple(i for i in omit if i < 11), day, flow)
                    tr = parse(cross.pop(key))
                    common = set(mix.CASES)
                    for f in ms.TRANSFER:
                        k = f if f in ("Hq", "Hr") else f+"_sd"
                        ratio = a[k]/row[k]
                        ok = {name for name, q in intervals.items()
                              if q[f][0]-geo.TOL <= ratio <= q[f][1]+geo.TOL}
                        compare(tr, {f: ratio, f+"_within": len(ok),
                                     f+"_min": min(q[f][0] for q in intervals.values()),
                                     f+"_max": max(q[f][1] for q in intervals.values())})
                        common &= ok
                    require(len(common) == tr["all_intervals"], "Wrong interval intersections")
    require(not any([t, z, c, obs, cross]), "Unexpected rows")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("base", "source", "archive"):
        cli.add_argument("--"+arg, type=Path, required=True)
    args = cli.parse_args()
    replay(args.base, args.source, args.archive)
    print("Replayed all private rows from pairwise differences. No LP optimization.")
