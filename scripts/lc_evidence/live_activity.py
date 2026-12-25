"""#393. Activity, output and stocks on the existing #391 histories. No policy changes."""
import argparse
from calendar import monthrange
from itertools import product
from pathlib import Path

import numpy as np

from . import live_replay as old
from .record import (ROOT, VERIFY, digest, fingerprints, finish, mapped, months, private_directory,
                     read, require, rows, write_json)

PLAN = ROOT / "references/lc_evidence_live_activity_20261225.json"
require(digest(PLAN, True) == "78b6d90c79b9f56d5e2fc8f7138a34049b424fbf564ea544275dcec46d8899b2",
        "Changed #393 plan")
P = read(PLAN)
OUT = VERIFY / PLAN.name
PRIOR = {k: VERIFY/f"lc_evidence_{k}_20261225.json" for k in P["sources"]}
FILES = [PLAN, Path(__file__).resolve(), *PRIOR.values(), Path(old.__file__).resolve(),
         Path(old.data.__file__).resolve(), old.data.INPUT, old.data.ANCHOR]
TOL = P["tol"]
EPS = P["sign_zero"]
FIELDS = P["targets"]
ROUTES = ["sc", "mica", "salt"]
MONTHS = months("2024-05", "2025-09")
END = MONTHS[3:]
IDENTITIES = {"aggregate": ("q", "rate", "denom"), "components": ("q", "rate_component", "scale_component"),
              "relative": ("rel_q", "rel_rate", "rel_scale"), "inventory": ("inv", "stock_to_q", "q")}
SHIFT = {"q_day": -1., "denom_day": -1., "stock_days": 1., "stock_to_denom_day": 1.}
MATCH = {"q_day": "q", "denom_day": "denom", "stock_days": "stock_to_q"}
UNCERTAIN = ["rate", "denom", "denom_day", "rate_component", "scale_component", "rate_fixed",
             "rate_installed", "rel_rate", "rel_scale", "stock_to_denom_day"]


def assert_same(a, b):
    np.testing.assert_allclose(a, b, atol=TOL, rtol=0.)


def exposure(a, b):
    """Two-end log average of route shares. Fixed levels are allowed."""
    w = a/a.sum(axis=1, keepdims=True)
    x = b/b.sum(axis=1, keepdims=True)
    d = np.log(x/w)
    v = w*np.divide(np.expm1(d), d, out=np.ones_like(d), where=d != 0.)
    return v/v.sum(axis=1, keepdims=True)


def movements(a, b, shares):
    """Per-history log decompositions. The calendar shift is added after taking the weighted mean."""
    q0, u0, i0, k0 = a
    q1, u1, i1, k1 = b
    require(all(np.isfinite(v).all() and v.min() > 0. for v in (*a, *b)), "Positive activity measures")
    total = np.log(q1.sum(1)/q0.sum(1))
    stock = np.log(i1/i0)
    denom = np.log((q1/u1).sum(1)/(q0/u0).sum(1))
    growth, rate = np.log(q1/q0), np.log(u1/u0)
    w = exposure(q0, q1)
    rest = exposure(q0[:, 1:], q1[:, 1:])
    scale = growth-rate
    rel = growth[:, 0]-np.log(q1[:, 1:].sum(1)/q0[:, 1:].sum(1))

    def aggregation(x):
        return (w*x).sum(1)

    def relative(x):
        return x[:, 0]-(rest*x[:, 1:]).sum(1)

    assert_same(aggregation(growth), total)
    assert_same(relative(growth), rel)
    data = dict(q=total, q_day=total, q_equal_month=total, q_fixed=growth@shares,
                rate=total-denom, denom=denom, denom_day=denom,
                rate_component=aggregation(rate), scale_component=aggregation(scale),
                rate_fixed=rate@shares, rate_installed=total-np.log(k1/k0),
                rel_q=rel, rel_rate=relative(rate), rel_scale=relative(scale), inv=stock,
                stock_to_q=stock-total, stock_days=stock-total, stock_equal_month=stock-total,
                stock_to_denom_day=stock-denom)
    require(list(data) == FIELDS, "Fixed targets")
    return np.column_stack(list(data.values()))


def calendar(values, days, observed=False):
    ans = values.copy()
    require(len(days) == len(values)+1 and min(days) > 0., "True adjacent month lengths")
    d = np.diff(np.log(days))
    edits = dict(SHIFT)
    if observed:
        edits.update(q_equal_month=-1., stock_equal_month=1.)
    for key, sign in edits.items():
        ans[:, FIELDS.index(key)] += sign*d
    return ans


def history(q, rates, stock, shares, days):
    def v(idx):
        output, u = q[idx], rates[idx]
        # This is a survey denominator, never a measurement of the physical capital stock.
        return output, u, stock[idx], (output/u).sum(1)
    x = movements(v(slice(None, -1)), v(slice(1, None)), shares)
    return calendar(x, days, True)


def survey(study, version, panel):
    run = study/"真实校准_20261225"
    folder = run/("工艺"+version)
    source = read(PRIOR["emp_routes"])
    require(read(folder/"audit.json") == source, "Frozen route source")
    file = source["local_sha256"]["routes.csv"]
    calendar_plan = read(old.data.INPUT)
    require(calendar_plan["tables"]["routes"][1] == file and
            calendar_plan["rate_uncertainty_pp"] == .5, "Same #323 measurement")
    archive = mapped(rows(folder/"routes.csv", file), "month")

    def values(labels, suffix):
        return np.array([[float(archive[m][k+suffix]) for k in ROUTES] for m in labels])
    pre = values(months(*P["prior_train"]), "_t")
    shares = pre.sum(0)/pre.sum()
    assert_same(shares, np.asarray(read(old.data.ANCHOR)["shares"]))
    q = values(MONTHS, "_t")
    u = values(MONTHS, "_pct")/100.
    require([z["month"] for z in panel] == MONTHS and np.min(u) > .005, "Observation scope")
    assert_same(q.sum(1), np.array([z["q"] for z in panel]))
    days = np.array([monthrange(*map(int, m.split("-")))[1] for m in MONTHS])
    require([int(archive[m]["days"]) for m in MONTHS] == days.tolist(), "Month lengths")
    stamp = {archive[m]["report_date"] for m in MONTHS}
    stocks = np.array([z["U"] for z in panel])
    y = history(q[2:], u[2:], stocks[2:], shares, days[2:])
    old_market = old.observed(panel, "spot", "close")
    assert_same(y[:, [FIELDS.index(k) for k in ("q", "inv")]], old_market[:, 1:3])
    bounds = [y]
    for s in product([-.005, .005], repeat=6):
        rate = u[2:].copy()
        rate[::2] += s[:3]
        rate[1::2] += s[3:]
        bounds.append(history(q[2:], rate, stocks[2:], shares, days[2:]))
    lower, upper = np.min(bounds, axis=0), np.max(bounds, axis=0)
    return y, lower, upper, shares, days[2:], sorted(stamp), old_market[:, 0]


def domain(live, item):
    mode, term = item["mode"], item["term"]
    ix = {k: j for j, k in old.SCHEDULE.items()}[item["profile"]]
    if ix:
        return live/"时序树A"/f"s{ix:02}"/mode/term/"d5"
    if mode == "near":
        return live/"限仓树A/c006/near"/term/"d5"
    return live/"库存底线A/c006"/term/"d5/direct"


def allocations(m, x, v):
    """Replay the original line dispatch using the filed duals, not an unconstrained allocation."""
    n = m.npositive
    positive = np.exp(v[:, :n])*m.positive_anchor
    h = v[:, n:n+2]
    levels = m.recover(x, positive, np.column_stack((h, -h.sum(1))))
    z = old.gate.co.root.cap.dispatch(m, levels, v[:, -6:]*m.c0.spot)
    output = np.column_stack([z["q_"+k] for k in ROUTES])
    activity = np.column_stack([z["a_"+k] for k in ROUTES])
    exposure = m.usable*m.shares*activity
    installed = m.usable*(x[:, 6]+x[:, 9:11]@m.p.ramp_weights)
    assert_same(exposure, output+z["space"][:, :3]+z["space"][:, 3:])
    assert_same(output.sum(1), z["q"])
    require(np.min(z["space"]) >= -1e-8 and np.min(z["physical"]) > 0., "Physical operating support")
    return (output, output/exposure, z["physical"], installed), z


def archive(live, item, m, shares):
    folder = domain(live, item)
    meta = read(folder/"audit.json")
    require(meta["depth"] == 5 and meta["passed"] and meta["closure"] == item["term"] and
            meta["artifact"] == item["solution"] == digest(folder/"solution.npz") and
            meta.get("policy", meta.get("source")) == item["policy"], "Frozen tree")
    assert_same(np.asarray(m.primitive[:2]), np.asarray(item["scale"]))
    assert_same(m.shares, shares)
    with np.load(folder/"solution.npz", allow_pickle=False) as f:
        x = [f["x"+str(j)] for j in range(5)]
        v = [f["v"+str(j)] for j in (3, 4)]
    require([len(l) for l in x] == [1, 8, 64, 512, 4096], "All paths")
    a, z0 = allocations(m, x[3], v[0])
    b, z1 = allocations(m, x[4], v[1])
    a = tuple(np.repeat(l, 8, axis=0) for l in a)
    changes = movements(a, b, shares)
    price = np.log(z1["spot"]/np.repeat(z0["spot"], 8))
    basis = np.log(z1["forward"]/z1["spot"])
    predicted = np.column_stack([price, changes[:, 0], changes[:, FIELDS.index("inv")], basis])
    # Derive the two filtered signals directly from the stored states, preserving all shocks.
    samples = np.array([np.repeat(state[:, :2], 8**(4-j), axis=0) for j, state in enumerate(x)])
    filtered = (samples[1:]-samples[:-1]*[.8, .75]).transpose(1, 0, 2)
    signs = m.eps[1::2, :3][np.array(list(product(range(8), repeat=4)))]
    expected = old.schedule(signs, np.asarray(item["scale"]), old.news.kernel(item["profile"]))
    assert_same(filtered, expected)
    zero = abs(z1["inv"]) <= 1e-8
    require(int(zero.sum()) == item["zeros"], "No deletion of zero unpledged stocks")
    return changes, predicted, filtered, zero


def paths(study, version, panel):
    for k, val in P["sources"].items():
        require(digest(PRIOR[k], True) == val, "Prior certificate changed: "+k)
    parent = old.validate(read(old.OUT))
    live = study/"实据校核_20261225"
    folder = live/("实绩代入"+version)
    require(read(folder/"audit.json") == parent, "Wrong replay folder")
    items = rows(folder/"paths.csv", parent["local_sha256"]["paths.csv"])
    require(len(items) == 12*4*14 and all(z["passed"] for z in parent["trials"]), "Frozen 391 scope")
    return parent["trials"], items, old.windows(panel, "material_622")


def weights(filtered, windows, role, sd):
    residual = (windows[:, None]-filtered[None])/np.asarray(sd)
    loss = np.zeros(residual.shape[:2])
    if role in ("cost", "both"):
        loss += (residual[:, :, :, 1]**2).sum(2)
    if role in ("demand", "both"):
        loss += (residual[:, :, -2:, 0]**2).sum(2)
    w = np.exp(-.5*(loss-loss.min(1, keepdims=True)))
    w /= w.sum(1, keepdims=True)
    require(role in P["roles"] and w.shape == (14, 4096) and np.all(w > 0), "Complete support")
    assert_same(w, old.kernel(*old.deviations(filtered, windows, sd, 2), role, 1))
    return w


def replay_check(central, item, role, w, fitted, zero):
    selected = [row for row in central if row["role"] == role and
                all(row[k] == item[k] for k in ("profile", "mode", "term"))]
    require([r["end"] for r in selected] == END, "Wrong endpoints")
    target = np.array([[float(z[k]) for k in old.KEYS+["neff", "share"]] for z in selected])
    result = np.column_stack([w@fitted, 1./np.sum(w*w, axis=1), w@zero])
    # Effective counts can differ in their last digits. Check relative to the full support.
    scale = np.array([1, 1, 1, 1, 4096, 1])
    assert_same(result/scale, target/scale)
    return float(abs(target[:, :4]-result[:, :4]).max())


def correlation(a, b):
    return (float(np.corrcoef(a, b)[0, 1]) if min(np.ptp(a), np.ptp(b)) > EPS else None)


def rmse(x):
    return float(np.sqrt(np.mean(x*x)))


def agreement(x, y):
    return int(np.sum(((x > EPS) & (y > EPS)) | ((x < -EPS) & (y < -EPS))))


def metric(y, f, prior, lo, hi):
    require(np.all(lo <= y) and np.all(y <= hi) and len(y) == len(END), "All review endpoints")
    err = f-y
    gains = (prior-y)**2-err**2
    actual = rmse(y)
    require(actual > EPS, "Positive historical scale")
    best = np.maximum(np.maximum(lo-f, f-hi), 0.)
    worst = np.maximum(abs(lo-f), abs(hi-f))
    low_hits = int(np.sum(((lo > EPS) & (f > EPS)) | ((hi < -EPS) & (f < -EPS))))
    high_hits = int(np.sum(((hi > EPS) & (f > EPS)) | ((lo < -EPS) & (f < -EPS))))
    hits = agreement(y, f)
    require(low_hits <= hits <= high_hits and rmse(best) <= rmse(err)+EPS and
            rmse(err) <= rmse(worst)+EPS, "Rounding envelopes")
    return dict(agreement=hits, rmse=rmse(err), mae=float(abs(err).mean()), corr=correlation(y, f),
                zero_ratio=rmse(err)/actual, rmse_gain=rmse(prior-y)-rmse(err),
                date_wins=int((gains > EPS).sum()), early=rmse(err[:7]), late=rmse(err[7:]),
                first_gain=rmse(prior[:7]-y[:7])-rmse(err[:7]),
                last_gain=rmse(prior[7:]-y[7:])-rmse(err[7:]),
                hit_min=low_hits, hit_max=high_hits, low_rmse=rmse(best), high_rmse=rmse(worst))


def identity(errors):
    report = []
    for name, keys in IDENTITIES.items():
        total, a, b = [errors[:, FIELDS.index(k)] for k in keys]
        assert_same(total, a+b)
        base = (total@total)
        require(base > EPS, "Nonzero joint error")
        row = dict(identity=name, mse=float(base/len(total)), left=float(a@a/base),
                   right=float(b@b/base), interaction=float(2*(a@b)/base))
        assert_same(row["left"]+row["right"]+row["interaction"], 1.)
        report.append(row)
    for key, match in MATCH.items():
        assert_same(errors[:, FIELDS.index(key)], errors[:, FIELDS.index(match)])
    return report


def bounds(a):
    x = [z for z in a if z is not None]
    return [min(x), max(x)] if x else None


def count(v):
    values = np.asarray(v)
    return [int((values > EPS).sum()), int((abs(values) <= EPS).sum()), int((values < -EPS).sum())]


def aggregates(scores, decomp):
    summary = {}
    for role in P["roles"]:
        group = [s for s in scores if s["role"] == role]
        result = {}
        for key in FIELDS:
            current = [z for z in group if z["target"] == key]
            require(len(current) == 12, "All twelve trees")
            recap = {k: bounds(z[k] for z in current) for k in
                     ("rmse", "agreement", "corr", "zero_ratio", "rmse_gain", "date_wins", "early", "late")}
            recap.update(gain=count([z["rmse_gain"] for z in current]),
                         both_halves=sum(int(min(z["first_gain"], z["last_gain"]) > EPS) for z in current),
                         move_hits=count([z["hit_gain"] for z in current]),
                         supported=sum(int(z["corr"] is not None) for z in current))
            if key in UNCERTAIN:
                recap.update(hit_bound=[min(z["hit_min"] for z in current), max(z["hit_max"] for z in current)],
                             error_bound=[min(z["low_rmse"] for z in current), max(z["high_rmse"] for z in current)])
            result[key] = recap
        partitions = {}
        for k in IDENTITIES:
            sub = [z for z in decomp if z["role"] == role and z["identity"] == k]
            require(len(sub) == 12, "All error splits")
            partitions[k] = {name: bounds(z[name] for z in sub)
                             for name in ("left", "right", "interaction")}
        summary[role] = dict(metrics=result, decomposition=partitions)
    return summary


def run(study, version):
    panel = old.data.panel(study)
    trials, central, windows = paths(study, version, panel)
    observed, low, high, shares, days, stamps, price = survey(study, version, panel)
    params = old.tree.sc.settings(study/"真实校准_20261225")
    sd = [old.news.filtered()["material_622"], read(old.tree.sc.cost.OUT)["settings"]["composite"]["sigma"]]
    error = 0.
    evaluations, comparisons, decomposition = [], [], []
    for item in trials:
        label = item["profile"]
        profile = {"original": 0, "front": 1, "half": 3}[label]
        m = (old.tree.alt.model(profile, params).core if profile else
             old.tree.sc.model(old.tree.sc.CASES[6], params).core)
        changes, fitted, filtered, zero = archive(study/"实据校核_20261225", item, m, shares)
        prior = calendar(np.broadcast_to(changes.mean(0), observed.shape), days)
        name = {k: item[k] for k in ("profile", "mode", "term")}
        for role in P["roles"]:
            w = weights(filtered, windows, role, sd)
            error = max(error, replay_check(central, item, role, w, fitted, zero))
            pred = calendar(w@changes, days)
            key = dict(**name, role=role)
            if role == "prior":
                assert_same(pred, prior)
            for row in identity(pred-observed):
                decomposition.append(dict(**key, **row))
            for j, target in enumerate(FIELDS):
                y, f, base = observed[:, j], pred[:, j], prior[:, j]
                score = metric(y, f, base, low[:, j], high[:, j])
                hitgain = score["agreement"]-agreement(y, base)
                comparisons.append(dict(**key, target=target, hit_gain=hitgain, **score))
                for i, month in enumerate(END):
                    evaluations.append(dict(**key, target=target, month=month, observed=y[i], implied=f[i],
                                            prior=base[i], error=f[i]-y[i], lower=low[i, j], upper=high[i, j]))
                if target in ("q", "inv"):
                    position = 1 if target == "q" else 2
                    for field in ("rmse", "mae", "agreement"):
                        assert_same(score[field], item["central"][role][field][position])
    require(len(evaluations) == 12*4*14*len(FIELDS), "No missing trial")
    reference = {k: dict(positive=int((y > EPS).sum()), negative=int((y < -EPS).sum()), rms=rmse(y),
                         ambiguous=int(((low[:, j] <= EPS) & (high[:, j] >= -EPS)).sum()),
                         spot_corr=correlation(y, price)) for j, (k, y) in enumerate(zip(FIELDS, observed.T))}
    result = dict(sha256_lf=fingerprints(FILES), id=393, series=reference, releases=stamps, endpoints=len(END),
                  trees=len(trials), arms=P["roles"], main_error=error, scenarios=len(comparisons),
                  roles=aggregates(comparisons, decomposition), refit=False)
    return result, {"predictions.csv": evaluations, "scores.csv": comparisons, "errors.csv": decomposition}


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--study", type=Path, required=True)
    args.add_argument("--version", choices=("A", "B"), required=True)
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--public", action="store_true")
    a = args.parse_args()
    cert, tables = run(a.study, a.version)
    report = finish(private_directory(a.out), cert, tables)
    if a.public:
        write_json(OUT, report)
    else:
        require(report == read(OUT), "Repeat mismatch")
    print(cert["trees"], cert["scenarios"], cert["main_error"])


if __name__ == "__main__":
    main()
