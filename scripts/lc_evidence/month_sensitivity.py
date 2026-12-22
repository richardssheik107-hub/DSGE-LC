"""Section 138. Calendar effects and exact mask-by-mask re-centering of section 135."""
import argparse
from calendar import monthrange
import json
from pathlib import Path

import numpy as np

from . import month_sensitivity_geometry as geo
from . import target_precision_bridge as br
from .record import (VERIFY, check_hashes, close, fingerprints, finish, mapped, months, private_directory,
                     read, require, write_json)

mix = geo.mix
SPEC = VERIFY/"lc_evidence_month_sensitivity_scope_20261223.json"
OUT = VERIFY/"lc_evidence_month_sensitivity_20261223.json"
FILES = list(dict.fromkeys([*mix.FILES, mix.OUT, *br.FILES, br.OUT, SPEC,
                            Path(geo.__file__).resolve(), Path(__file__).resolve().with_name("month_sensitivity_replay.py"),
                            Path(__file__).resolve()]))
WINDOWS = {"short": 11, "extended": 15}
LEVELS = months("2024-05", "2025-08")
FLOWS = ("monthly", "intensity", "literal")
COMPARE = ("q", "qr", "joint", "matched")
TRANSFER = ("p", "q", "r", "Hq", "Hr")
MASKS = ("full", "change", "level")
TOL = geo.TOL


def observed(base):
    # Section 122 re-pairs prices, CPI, next delivery month and output from hashed archives.
    path = base/"排产时点_20261220/库存口径/正式"
    price, spread, physical = br.load(base, path, read(br.tp.OUT))
    panel = mapped(br.tp.tc.costs.panel(base), "month")
    q, r = physical[:2]
    flow, days = [], []
    for month in LEVELS:
        row = panel[month]
        ton = sum(float(row[key+"_t"]) for key in ["sc", "mica", "salt"])
        close(ton+float(row["recycle_t"]), float(row["paired_t"]), 1.e-9)
        close(float(row["sum_gap_t"]), 0., 1.e-9)
        flow.append(ton)
        days.append(monthrange(*map(int, month.split("-")))[1])
    d = np.diff(np.log(days))
    close(max(abs(q-np.diff(np.log(flow)))), 0., 1.e-12)
    close(max(abs(q-d-np.diff(np.log(30*np.array(flow)/days)))), 0., 1.e-12)
    return dict(p=np.diff(price[5:21], axis=0), b=spread[5:20], q=q, r=r, d=d)


def sample(data, n, omit, day, flow):
    require(flow in FLOWS and day in range(1, 11), "Unknown measurement")
    keep = geo.kept(n, omit)
    p, b = [data[k][keep, day-1] for k in ["p", "b"]]
    q, r, d = [data[k][keep] for k in ["q", "r", "d"]]
    if flow != "monthly":
        q = q-d
    v = np.cov([p, q, r, b, d], ddof=1)
    sd = np.sqrt(np.diag(v))
    require(min(sd[:4]) > 0., "Empirical dispersion")
    hq, hr = sd[1:3]/sd[0]
    # If both are literal monthly volumes, a deterministic subtraction contributes
    # its own variance but zero expected covariance with a zero-mean model response.
    stochastic = hq*hq - (v[4, 4]/v[0, 0] if flow == "literal" else 0.)
    return dict(p_sd=float(sd[0]), q_sd=float(sd[1]), r_sd=float(sd[2]), days_sd=float(sd[4]),
                q_days_cov=float(v[1, 4]), pq=float(v[0, 1]/sd[0]/sd[1]),
                pb=float(v[0, 3]/sd[0]/sd[3]), pb_beta=float(v[0, 3]/v[0, 0]),
                Hq=float(hq), Hr=float(hr), latent2=float(stochastic))


def contributions(data, day, flow):
    """Centered sum-of-squares shares: first 11, extra 4, and mean displacement."""
    series = [data["p"][:, day-1], data["q"]-(data["d"] if flow == "intensity" else 0.), data["r"]]
    out = {}
    for key, x in zip(["p", "q", "r"], series):
        a, b = x[:11], x[11:]
        ss = np.array([10*a.var(ddof=1), 3*b.var(ddof=1), 44./15*(a.mean()-b.mean())**2])
        out[key] = (ss/(14*x.var(ddof=1))).tolist()
        close(sum(out[key]), 1., 1.e-11)
    return out


def key(n, omit):
    mode = MASKS[len(omit)]
    label = LEVELS[omit[0]+1] if omit else ""
    return dict(n=n, mode=mode, label=label)


def empirical(n, omit, data, parent, bridge):
    rows = {}
    for day in range(1, 11):
        for flow in FLOWS:
            a = sample(data, n, omit, day, flow)
            if not omit and flow == "monthly":
                b = bridge["joint"]["core" if n == 11 else "extended"][str(day)]
                close(a["pq"], b["pq"], 1.e-11)
                close(a["pb"], b["now"], 1.e-11)
                if day == 10:
                    raw = parent["targets"]["short" if n == 11 else "extended"]["common_last"]
                    for k, i in zip(["pq", "pb", "Hq", "Hr"], [0, 2, 8, 10]):
                        close(a[k], raw[i], 1.e-11)
            if flow == "intensity":
                m = rows[day, "monthly"]
                close(m["q_sd"]**2, a["q_sd"]**2+a["days_sd"]**2+2*a["q_days_cov"], 1.e-12)
            rows[day, flow] = a
    return rows


def encode(cert):
    return json.dumps(cert, allow_nan=False, separators=(",", ":"))


def cases_for_mask(n, omit, mat, obs, parent, elementary, proofs):
    """Record every original policy, including infeasibility and all failed signs."""
    tag = "short" if n == 11 else "extended"
    scale, records = [], {u: [] for u in obs}
    for name, m in mat.items():
        h = m/m[:, geo.PP, None]
        t = geo.thresholds(h)
        limits = dict(cap=t["cap"]["upper"]**.5, floor=(-t["floor"]["upper"])**.5)
        scale.append(limits)
        elementary.append(dict(**key(n, omit), case=name, **limits, cert=encode(t)))
        for (day, flow), row in obs.items():
            target = (row["latent2"], row["Hr"]**2, row["Hq"])
            cert, values = geo.supports(h, target, rho=row["pq"])
            if day == 10 and flow == "monthly" and not omit:
                geo.check_full(m, limits, values, parent["cases"][name]["periods"][tag])
            if values["q"] is not None and values["q"] > TOL:
                require(target[0] <= limits["cap"]**2+TOL, "Quantity threshold")
            if values["joint"] is not None and values["joint"] > TOL:
                require(target[0] >= limits["floor"]**2-TOL, "Basis threshold")
            records[day, flow].append(values)
            proofs.append(dict(**key(n, omit), day=day, flow=flow, case=name,
                               **values, cert=encode(cert)))
    common = {"cap": max(a["cap"] for a in scale), "floor": min(a["floor"] for a in scale)}
    out = {}
    for (day, flow), row in obs.items():
        a = dict(**key(n, omit), day=day, flow=flow, **row, **common)
        for field in COMPARE:
            vals = [x[field] for x in records[day, flow] if x[field] is not None]
            a[field] = max(vals, default=None)
            a[field+"_feasible"] = len(vals)
            a[field+"_positive"] = sum(x > TOL for x in vals)
        out[day, flow] = a
    return out


def transfer(omit, matrices, results, proofs):
    pair = [(11, tuple(i for i in omit if i < 11)), (15, omit)]
    by_case = {}
    for name in mix.CASES:
        case, cert = geo.cross(*(matrices[k][name] for k in pair))
        by_case[name] = case
        proofs.append(dict(**key(15, omit), case=name, bands=encode(case), cert=encode(cert)))
    rows = []
    for d in range(1, 11):
        for flow in FLOWS[:2]:
            a, b = [results[k][d, flow] for k in pair]
            z = dict(**key(15, omit), day=d, flow=flow)
            compatible = set(mix.CASES)
            for field in TRANSFER:
                name = field if field in ("Hq", "Hr") else field+"_sd"
                ratio = a[name]/b[name]
                z[field] = ratio
                z[field+"_min"] = min(c[field][0] for c in by_case.values())
                z[field+"_max"] = max(c[field][1] for c in by_case.values())
                valid = [k for k, c in by_case.items() if c[field][0]-TOL <= ratio <= c[field][1]+TOL]
                z[field+"_within"] = len(valid)
                compatible.intersection_update(valid)
            z["all_intervals"] = len(compatible)
            close(z["Hq"], z["q"]/z["p"], 1.e-11)
            close(z["Hr"], z["r"]/z["p"], 1.e-11)
            rows.append(z)
    return rows


def span(rows, k):
    values = [row[k] for row in rows if row[k] is not None]
    return [min(values), max(values)] if values else None


def collect(rows):
    t = dict(count=len(rows))
    if "pq" in rows[0]:
        for field in ["pq", "pb", "pb_beta", "Hq", "Hr", "latent2", "cap", "floor", *COMPARE]:
            t[field] = span(rows, field)
        t["market_pq"] = sum(z["pq"] > TOL for z in rows)
        t["market_both"] = sum(min(z["pq"], z["pb"]) > TOL for z in rows)
        t["above"] = sum(z["latent2"] > z["cap"]**2+TOL for z in rows)
        t["below"] = sum(z["latent2"] < z["floor"]**2-TOL for z in rows)
        gaps = [z["pb_beta"]-z["matched"] for z in rows
                if z["matched"] is not None and min(z["pb"], z["pq"]) > TOL]
        t["beta_min_gap"] = min(gaps, default=None)
        t["beta_upper_enough"] = sum(g <= TOL for g in gaps)
        for k in COMPARE:
            t[k+"_empty"] = sum(z[k] is None for z in rows)
            t[k+"_negative"] = sum(z[k] is not None and z[k] < -TOL for z in rows)
            t[k+"_positive"] = sum(z[k] is not None and z[k] > TOL for z in rows)
            t[k+"_coincide"] = sum(z[k+"_positive"] > 0 and z["pq"] > TOL and
                                   (k in ("q", "qr") or z["pb"] > TOL) for z in rows)
            if k in ("q", "qr"):
                gap = [z["pq"]-z[k] for z in rows if z[k] is not None]
                t[k+"_gap_min"] = min(gap, default=None)
                t[k+"_upper_enough"] = sum(z[k] is not None and z[k]+TOL >= z["pq"] for z in rows)
    else:
        for k in TRANSFER:
            t[k] = span(rows, k)
            t[k+"_below"] = sum(z[k]+TOL < z[k+"_min"] for z in rows)
            t[k+"_above"] = sum(z[k] > z[k+"_max"]+TOL for z in rows)
            t[k+"_within"] = sum(z[k+"_within"] > 0 for z in rows)
        t["all_intervals"] = sum(z["all_intervals"] > 0 for z in rows)
    return t


def summary(rows, n, flow):
    r = [z for z in rows if z["n"] == n and z["flow"] == flow]
    t = {"whole": [{k: v for k, v in z.items() if k not in {"n", "label", "mode", "flow"}}
                   for z in r if z["mode"] == "full"]}
    for mode in MASKS:
        group = [z for z in r if z["mode"] == mode]
        t[mode] = {"all": collect(group), "tenth": collect([z for z in group if z["day"] == 10])}
    return t


def validate(v):
    check_hashes(v, FILES)
    require(v["plan"] == read(SPEC) and v["plan"]["sessions"] == list(range(1, 11)) and
            list(v["windows"]) == list(WINDOWS) and list(v["transfer"]) == list(FLOWS[:2]),
            "Calendar design")
    parent, bridge = read(mix.OUT), read(br.OUT)
    check_hashes(parent, mix.FILES)
    check_hashes(bridge, br.FILES)
    for tag, n in [*WINDOWS.items(), ("transfer", 15)]:
        link = tag == "transfer"
        table = v["transfer"] if link else v["windows"][tag]
        require(list(table) == list(FLOWS[:2] if link else FLOWS), "Flow definitions")
        for flow, item in table.items():
            whole = item["whole"]
            require([z["day"] for z in whole] == list(range(1, 11)), "Quote days")
            require(collect(whole) == item["full"]["all"] and
                    collect(whole[-1:]) == item["full"]["tenth"], "Whole summary")
            for mode, w in zip(MASKS, [1, n, n-1]):
                for scope, mult in [("all", 10), ("tenth", 1)]:
                    c, total = item[mode][scope], w*mult
                    require(c["count"] == total, "Mask count")
                    if link:
                        for name in TRANSFER:
                            require(0 <= c["all_intervals"] <= c[name+"_within"] <= total and
                                    c[name+"_below"]+c[name+"_above"]+c[name+"_within"] <= total,
                                    "Window classification")
                    else:
                        require(0 <= c["market_both"] <= c["market_pq"] <= total and
                                0 <= c["joint_positive"] <= c["qr_positive"] <= c["q_positive"] <= total and
                                0 <= c["q_empty"] <= c["qr_empty"] == c["joint_empty"] <= c["matched_empty"] <= total and
                                0 <= c["beta_upper_enough"] <= c["matched_coincide"] <= c["joint_coincide"] and
                                c["above"]+c["below"] <= total, "Condition nesting")
                        for k in COMPARE:
                            require(0 <= c[k+"_coincide"] <= c[k+"_positive"] and
                                    c[k+"_positive"]+c[k+"_negative"]+c[k+"_empty"] <= total,
                                    "Numerical guard")
            for i, z in enumerate(whole):
                if link:
                    for k in TRANSFER:
                        name = k if k in ("Hq", "Hr") else k+"_sd"
                        a, b = [v["windows"][p][flow]["whole"][i][name] for p in WINDOWS]
                        close(z[k], a/b, 1.e-11)
                    continue
                close(z["Hq"], z["q_sd"]/z["p_sd"], 1.e-11)
                close(z["Hr"], z["r_sd"]/z["p_sd"], 1.e-11)
                close(z["latent2"], z["Hq"]**2 -
                      ((z["days_sd"]/z["p_sd"])**2 if flow == "literal" else 0.), 1.e-11)
                raw = table["monthly"]["whole"][i]
                if flow != "monthly":
                    close(raw["q_sd"]**2, z["q_sd"]**2+z["days_sd"]**2+2*z["q_days_cov"], 1.e-11)
                ref = bridge["joint"]["core" if n == 11 else "extended"][str(i+1)]
                close(z["pb"], ref["now"], 1.e-11)
                close(raw["pq"], ref["pq"], 1.e-11)
            if not link:
                raw = table["monthly"]["whole"][-1]
                limits = [mix.bounds(c["periods"][tag]) for c in parent["cases"].values()]
                for k, col, f in [("q", "total_pq_high", max), ("qr", "total_relative_pq_high", max),
                                  ("cap", "break_same_direction_any", max),
                                  ("floor", "break_positive_spread_any", min)]:
                    close(raw[k], f(x[col] for x in limits), 1.e-8)
                close(raw["Hq"], parent["targets"][tag]["common_last"][8], 1.e-11)
                close(raw["Hr"], parent["targets"][tag]["common_last"][10], 1.e-11)
    for flow in FLOWS[:2]:
        for i, z in enumerate(v["shares"][flow]):
            for k, shares in z.items():
                close(sum(shares), 1., 1.e-11)
                close(shares[0], 10./14*v["transfer"][flow]["whole"][i][k]**2, 1.e-11)
    return v


def run(base, source, out):
    private_directory(out)
    parent = mix.validate(read(mix.OUT))
    bridge = br.validate(read(br.OUT))
    data = observed(base)
    inputs = {name: geo.responses(raw) for name, raw in mix.archived(source).items()}
    proofs, thresholds, bands = [], [], []
    matrices, results = {}, {}
    for tag, n in WINDOWS.items():
        for omit in geo.masks(n):
            matrices[n, omit] = {k: geo.moments(x, n, omit) for k, x in inputs.items()}
            obs = empirical(n, omit, data, parent, bridge)
            results[n, omit] = cases_for_mask(n, omit, matrices[n, omit], obs, parent, thresholds, proofs)
        print(tag, len(geo.masks(n)), "masks checked", flush=True)
    rows = [row for block in results.values() for row in block.values()]
    cross = [z for omit in geo.masks(15) for z in transfer(omit, matrices, results, bands)]
    require(list(map(len, [proofs, thresholds, rows, bands, cross])) == [10920, 364, 1560, 210, 600],
            "Incomplete archive")
    record = dict(plan=read(SPEC), sha256_lf=fingerprints(FILES),
                  followup="After the first pass, enforce both Hq and Hr and the exact empirical price-output "
                           "correlation within a single variance combination. Maximize the price-basis "
                           "covariance scaled by price variance. Count coincidence only if both data signs "
                           "are positive and this maximum is positive. After checking signs, compare that "
                           "upper bound directly with the empirical covariance scaled by price variance.",
                  windows={tag: {flow: summary(rows, n, flow) for flow in FLOWS}
                           for tag, n in WINDOWS.items()},
                  transfer={flow: summary(cross, 15, flow) for flow in FLOWS[:2]},
                  shares={flow: [contributions(data, d, flow) for d in range(1, 11)]
                          for flow in FLOWS[:2]})
    return finish(out, validate(record), {"masks.csv": rows, "proofs.csv": proofs,
                                          "thresholds.csv": thresholds, "bands.csv": bands,
                                          "transfer.csv": cross})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("base", "source", "out"):
        cli.add_argument("--"+arg, type=Path)
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    if args.out is None:
        require(not args.publish and not args.source and not args.base, "Select new private folder")
        validate(read(OUT))
        print("Portable summaries, source hashes and parent links checked. Private rows not rerun.")
    else:
        require(args.base and args.source, "Need original study and section 121 archives")
        result = run(args.base, args.source, args.out)
        if args.publish:
            write_json(OUT, result)
        print("Checked 52 masks and 30 transfers across all 7 designs.")
