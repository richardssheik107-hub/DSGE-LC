"""Independent #393 reconstruction and common-period rounding sensitivity."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import live_activity as x
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, mapped, months,
                     private_directory, read, require, rows, write_json)

PLAN = ROOT / "references/lc_evidence_live_activity_audit_20261225.json"
require(digest(PLAN, True) == "e8342265af6c6d031a607d28f98aabe7f930a64bf2069ec286367c1d2fc42237",
        "Robustness plan")
P = read(PLAN)
OUT = VERIFY / PLAN.name
FILES = [*x.FILES, x.OUT, PLAN, Path(__file__).resolve()]
KINDS = ["cost", "demand", "both"]


def mean_shares(q, p):
    """Integrate the geometric interpolation, avoiding log-mean division."""
    nodes, w = np.polynomial.legendre.leggauss(16)
    left = q/q.sum(1)[:, None]
    right = p/p.sum(1)[:, None]
    avg = sum(a*left**(.5-.5*t)*right**(.5+.5*t) for a, t in zip(w, nodes))
    return avg/avg.sum(1)[:, None]


def changes(a, b, weights):
    q, cap, inv, k = a
    p, room, next_inv, l = b
    growth = np.log(p)-np.log(q)
    rates = growth+np.log(cap)-np.log(room)
    agg = np.log(p.sum(1))-np.log(q.sum(1))
    occupancy = np.log(p.sum(1)/room.sum(1))-np.log(q.sum(1)/cap.sum(1))
    rel = np.log(p[:, 0]/p[:, 1:].sum(1))-np.log(q[:, 0]/q[:, 1:].sum(1))
    w = mean_shares(q, p)
    v = mean_shares(q[:, 1:], p[:, 1:])
    u = (w*rates).sum(1)
    r = rates[:, 0]-(v*rates[:, 1:]).sum(1)
    stock = np.log(next_inv)-np.log(inv)
    return dict(q=agg, q_day=agg, q_equal_month=agg, q_fixed=growth@weights, rate=occupancy,
                denom=agg-occupancy, denom_day=agg-occupancy, rate_component=u, scale_component=agg-u,
                rate_fixed=rates@weights, rate_installed=np.log(p.sum(1)/l)-np.log(q.sum(1)/k),
                rel_q=rel, rel_rate=r, rel_scale=rel-r, inv=stock, stock_to_q=stock-agg,
                stock_days=stock-agg, stock_equal_month=stock-agg, stock_to_denom_day=stock-agg+occupancy)


def calendar(summary, key, days, observed=False):
    dr = np.log(days[1:]/days[:-1])
    if key in ["q_day", "denom_day"] or (observed and key == "q_equal_month"):
        return summary-dr
    if key in ["stock_days", "stock_to_denom_day"] or (observed and key == "stock_equal_month"):
        return summary+dr
    return summary


def measurements(study):
    folder = study/"真实校准_20261225/工艺B"
    ref = read(x.PRIOR["emp_routes"])["local_sha256"]
    data = mapped(rows(folder/"routes.csv", ref["routes.csv"]), "month")
    past = months("2023-01", "2024-04")
    names = ("sc", "mica", "salt")
    w = np.array([sum(float(data[t][k+"_t"]) for t in past) for k in names])
    w /= w.sum()
    tape = x.old.data.panel(study)[2:]
    q = np.array([[float(data[z["month"]][k+"_t"]) for k in names] for z in tape])
    u = .01*np.array([[float(data[z["month"]][k+"_pct"]) for k in names] for z in tape])
    i = np.array([z["U"] for z in tape])
    days = np.array([int(data[z["month"]]["days"]) for z in tape])
    full = (q, q/u, i, (q/u).sum(1))
    data = changes(tuple(z[:-1] for z in full), tuple(z[1:] for z in full), w)
    direct = {k: calendar(v, k, days, True) for k, v in data.items()}
    return q, u, w, days, direct


def recover(m, state, action):
    t = object.__new__(x.old.gate.co.root.cap.Cap)
    t.n, t.m, t.clock = m.npositive, m, m
    z = t.allocation(state, action)
    first2 = z["raw_use"]*m.feed0+np.column_stack([z["toll_sc"], z["toll_mica"]])
    outputs = np.column_stack([first2, z["q"]-first2.sum(1)])
    k = state[:, 6]+sum(coef*state[:, 9+i] for i, coef in enumerate(m.p.ramp_weights))
    return outputs, z["space"][:, :3]+z["space"][:, 3:]+outputs, z["physical"], k*m.usable


def coefficients(q, u, w, name, v):
    """Represent the change in a gain by endpoint prices/log rates, one vector per original month."""
    if name not in x.UNCERTAIN:
        return None
    if name in ("rate", "denom", "denom_day", "stock_to_denom_day", "rate_installed"):
        sign = 1 if name in ("denom", "denom_day") else -1
        return (sign*v[:, None], lambda a: np.log((q/a).sum(1, keepdims=True)))
    if name in ("rel_rate", "rel_scale"):
        a = np.column_stack((np.ones(len(v)), -mean_shares(q[:-1, 1:], q[1:, 1:])))
    elif name == "rate_fixed":
        a = np.broadcast_to(w, (len(v), 3))
    else:
        a = mean_shares(q[:-1], q[1:])
    sign = -1 if name in ("rel_scale", "scale_component") else 1
    return sign*v[:, None]*a, np.log


def interval(q, u, w, name, f, base, y):
    """Sharp bounds on the mean improvement in squared errors, keeping duplicated endpoints equal."""
    gain = ((base-y)**2-(f-y)**2)
    before = float(gain.mean())
    coefficient = coefficients(q, u, w, name, 2*(f-base)/len(y))
    if coefficient is None:
        return before, before
    c, levels = coefficient
    p = np.zeros_like(levels(u))
    p[1:] += c
    p[:-1] -= c
    d1 = p*(levels(u-.005)-levels(u))
    d2 = p*(levels(u+.005)-levels(u))
    return before+float(np.minimum(d1, d2).sum()), before+float(np.maximum(d1, d2).sum())


def check(study, folder):
    ref = read(x.OUT)
    check_hashes(ref, x.FILES)
    require(read(folder/"audit.json") == ref, "Wrong generation")
    raw = rows(folder/"predictions.csv", ref["local_sha256"]["predictions.csv"])
    grouped = defaultdict(list)
    for z in raw:
        grouped[tuple(z[k] for k in ("profile", "mode", "term", "role", "target"))].append(z)
    q, u, w, days, observed = measurements(study)
    models = read(x.old.OUT)["trials"]
    params = x.old.tree.sc.settings(study/"真实校准_20261225")
    tape = x.old.data.panel(study)
    sd = (x.old.news.filtered()["material_622"], read(x.old.tree.sc.cost.OUT)["settings"]["composite"]["sigma"])
    windows = x.old.windows(tape, "material_622")
    errors, results = [], []
    for trial in models:
        keys = tuple(trial[k] for k in ("profile", "mode", "term"))
        profile = keys[0]
        tree = x.old.tree
        if profile == "original":
            m = tree.sc.model(tree.sc.CASES[6], params).core
        else:
            m = tree.alt.model({"front": 1, "half": 3}[profile], params).core
        path = x.domain(study/"实据校核_20261225", trial)/"solution.npz"
        require(digest(path) == trial["solution"], "Archived histories")
        with np.load(path, allow_pickle=False) as f:
            left, right = (recover(m, f["x"+t], f["v"+t]) for t in ("3", "4"))
        left = tuple(np.repeat(z, 8, axis=0) for z in left)
        model = changes(left, right, w)
        signs = np.array(np.unravel_index(np.arange(4096), (8,)*4)).T
        shocks = m.eps[1::2, :3][signs]
        schedule = x.old.schedule(shocks, np.asarray(trial["scale"]), x.old.news.kernel(profile))
        d, c = x.old.deviations(schedule, windows, sd, 2)
        prior = {k: calendar(v.mean()+np.zeros(14), k, days) for k, v in model.items()}
        for role in x.P["roles"]:
            mass = x.old.kernel(d, c, role, 1)
            for target, data in model.items():
                compare = grouped.pop((*keys, role, target))
                require([z["month"] for z in compare] == x.END, "Endpoint coverage")
                prediction = calendar(mass@data, target, days)
                baseline = prior[target]
                actual = observed[target]
                values = np.column_stack([prediction, baseline, actual])
                submitted = np.array([[float(z[k]) for k in ("implied", "prior", "observed")] for z in compare])
                errors.append(float(abs(values-submitted).max()))
                if role == "prior":
                    continue
                delta = (baseline-actual)**2-(prediction-actual)**2
                lo, hi = interval(q, u, w, target, prediction, baseline, actual)
                require(lo <= delta.mean()+x.EPS and hi >= delta.mean()-x.EPS, "Rounding extremes")
                leave = (delta.sum()-delta)/13
                row = dict(profile=profile, mode=keys[1], term=keys[2], role=role, target=target,
                           mse_gain=float(delta.mean()), left=float(delta[:7].mean()), right=float(delta[7:].mean()),
                           low=lo, high=hi, omission_min=float(leave.min()), omission_max=float(leave.max()),
                           zero_gain=float(np.mean(actual**2-(prediction-actual)**2)))
                results.append(row)
    require(max(errors) < P["tolerance"] and not grouped and len(results) == 12*3*19, "Reconstructed outcomes")
    report = {}
    for role in KINDS:
        report[role] = {}
        for target in x.FIELDS:
            z = [r for r in results if r["role"] == role and r["target"] == target]
            require(len(z) == 12, "All trees")
            stats = {k: sum(int(r[k] > x.EPS) for r in z)
                     for k in ("mse_gain", "low", "left", "right", "omission_min", "zero_gain")}
            stats.update(worse_all_rounding=sum(int(r["high"] < -x.EPS) for r in z),
                         worse_all_omissions=sum(int(r["omission_max"] < -x.EPS) for r in z))
            report[role][target] = stats
    return dict(sha256_lf=fingerprints(FILES), scenarios=len(errors), comparisons=len(results),
                max_error=max(errors), robustness=report), {"robustness.csv": results}


def main():
    args = argparse.ArgumentParser()
    for k in ("study", "origin", "out"):
        args.add_argument("--"+k, type=Path, required=True)
    args.add_argument("--public", action="store_true")
    a = args.parse_args()
    cert, tables = check(a.study, a.origin)
    result = finish(private_directory(a.out), cert, tables)
    if a.public:
        write_json(OUT, result)
    else:
        require(result == read(OUT), "Recheck")
    print(cert["scenarios"], cert["max_error"])


if __name__ == "__main__":
    main()
