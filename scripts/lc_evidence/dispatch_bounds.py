"""Bounds on finite-horizon price/output moments, with separate fixed-branch failures."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import operations_omit as omit, reserved_grid as rg
from .record import (VERIFY, check_hashes, close, finish, fingerprints, private_directory,
                     read, require, rows, write_json)

bg = rg.bg
OUT = VERIFY/"lc_evidence_dispatch_bounds_20261220.json"
FILES = list(dict.fromkeys([*rg.FILES, rg.OUT, *omit.FILES, Path(__file__).resolve()]))
SPEC = dict(horizon=69, window=[34, 69], n=34, seed=202612200469, draws=32768,
            cases=["B9", "R26", "R44"], stages=[2048, 8192, 32768],
            group=["batch", "supported", "crossed"], crosschecks=1e-10,
            shocks=["demand", "material", "construction"], independent_signs=True)
KEYS = ("same", "p_leads", "q_leads", "same_plus_q_leads", "ratio")
LO, HI = SPEC["window"]


def peak(a):
    return float(np.max(abs(a)))


def coordinates(a):
    """Columns use the ratio of SDs in original units, never the CPI level itself."""
    require(np.all(np.isfinite(a)) and np.min(a[..., [0, 1], [0, 1]]) > 0, "Nonpositive variance")
    return np.stack([a[..., 0, 1], a[..., 0, 3], a[..., 1, 2],
                     a[..., 0, 1]+a[..., 1, 2], a[..., 0, 0]], axis=-1) / np.sqrt(
                         a[..., 0, 0]*a[..., 1, 1])[..., None]


def envelope(points):
    """Independent innovation variances are arbitrary nonnegative constants.

    Cauchy upper bound on the shared sum of geometric variance weights,
    and the complementary lower bound from min/max ratios.
    """
    require(points.shape == (3, 5) and np.all(np.isfinite(points)) and
            np.all(points[:, -1] > 0), "Innovation columns")
    m, M = min(points[:, -1]), max(points[:, -1])
    overlap = 2*np.sqrt(m*M)/(m+M)
    lo, hi = np.min(points, axis=0), np.max(points, axis=0)
    hi[:-1] *= np.where(hi[:-1] < 0, overlap, 1.)
    lo[:-1] *= np.where(lo[:-1] > 0, overlap, 1.)
    return lo, hi


def load(base, b, r):
    folder = base/"合同与生产_20261220"
    rb = rows(folder/"备货线性/branches.csv", r["local_sha256"]["branches.csv"])
    bb = rows(folder/"分批线性/impulse.csv", b["local_sha256"]["impulse.csv"])
    require(len(rb) == 90 and len(bb) == 42*69*4, "Loading counts")
    data = np.full((42, 69, 4, 7), np.nan)
    for row in bb:
        i, j, k = [int(row[t]) for t in ("case", "month", "shock")]
        require(0 <= i < 42 and 0 <= j < 69 and 0 <= k < 4 and
                np.isnan(data[i, j, k]).all(), "Duplicate response")
        data[i, j, k] = [float(row[t]) for t in ("spot", "q", "forward", "planned",
                                                "delivered", "order", "stock")]
    for t in b["cases"]:
        yield "B"+str(t["id"]), t, data[t["id"]]
    for t, row in zip(r["cases"], rb, strict=True):
        require(t["id"] == int(row["id"]), "Reservation order")
        yield "R"+row["id"], t, np.asarray(json.loads(row["loadings"]))


def margins(case, ir):
    """Check the same physical margins for B, including the inherited inventory level."""
    m, h, _ = bg.b.solve(case)
    fresh, _ = bg.og.loadings(m, h)
    require(peak(fresh-ir) < SPEC["crosschecks"], "Re-solved loadings")
    s = h["solution"]
    K = np.eye(m.ns, 4)*np.array(m.p.shock_scales)/m.scale[:4]
    span = []
    for _ in range(HI):
        span.append(K)
        K = s["transition"]@K
    x = np.array(span)*m.scale[None, :, None]

    def state(i):
        return np.r_[m.center[i], x[:, i].ravel()]

    def level(j, v):
        return v*np.r_[1., ir[:, :, j].ravel()]

    q, p, order = level(1, m.c0.q), level(0, m.c0.spot), level(5, m.c0.commitment)
    cap = state(6)+m.p.ramp_weights[0]*state(9)+m.p.ramp_weights[1]*state(10)
    due = state(19)
    old = m.p.inventory_survival*state(18)
    stock = np.r_[m.c0.inventory, ir[:, :, 6].ravel()*m.qref]
    v = q+old-stock
    toll = m.tau*due
    check = [m.share*v-old, (1-m.share)*v-toll, q-toll, v-due, q, cap-q,
             order, due, order+m.late*state(5), stock]
    if m.tau:
        material = state(1)*m.p.m_bar
        material[0] += m.p.m_bar
        check.append(p-material/2 + m.xi*(toll-m.theta*q))
    return float(min(k[0]-abs(k[1:]).sum() for k in check))


def metrics(x, y):
    """Each row is one realised 34-change history centered within that history."""
    a, b = (u-u.mean(axis=1, keepdims=True) for u in (x, y))
    p, q = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    require(min(p.min(), q.min()) > 0, "Constant history")
    same = (a*b).sum(axis=1)/(p*q)
    leads = (a[:, :-1]*b[:, 1:]).sum(axis=1)/(p*q)
    reverse = (b[:, :-1]*a[:, 1:]).sum(axis=1)/(p*q)
    return np.column_stack([same, leads, reverse, same+reverse, p/q])


def sample(tag, case, signs, x, y, ir, empirical, breaches):
    """Keep every history, including histories crossing a regime restriction."""
    crossed = np.zeros(len(signs), bool)
    if tag == "R44":
        # R44 only has a potential breach on free inventory.
        require(case["branch"] == "interior" and case["support"]["witnesses"] == 1 and
                case["support"]["lower"]["free"] < 0, "Unexpected crossing mode")
        qref = rg.rv.b.op.Operations(**bg.PLAN["fixed"], notice=0).qref
        level = case["anchor"]["free"]*case["anchor"]["q"]
        close(level-qref*abs(ir[:, :, 6]).sum(), case["support"]["lower"]["free"], 1e-11)
        w = np.zeros((HI, HI, 4))
        for k in range(HI):
            w[k, :k+1] = ir[k::-1, :, 6]
        stock = level+qref*(signs.reshape(len(signs), -1)@w.reshape(HI, -1).T)
        crossed = np.any(stock <= 0, axis=1)
        for i in np.flatnonzero(crossed):
            breach = np.flatnonzero(stock[i] <= 0)
            breaches.append(dict(tag=tag, path=i, first=breach[0], times=len(breach),
                                 first_stock=stock[i, breach[0]], worst=min(stock[i]),
                                 tape="".join("+" if u > 0 else "-" for u in signs[i].ravel())))
    mat = signs.reshape(len(signs), -1)
    a, b = [mat@u.reshape(SPEC["n"], -1).T for u in (x, y)]
    v = metrics(a, b)
    out = []
    for n in SPEC["stages"]:
        rows0 = v[:n]
        out.append(dict(n=n, quantiles=np.quantile(rows0, [.025, .5, .975], axis=0).tolist(),
                        positive=(rows0 > 0).sum(axis=0).tolist(),
                        at_least=(rows0 >= empirical).sum(axis=0).tolist(),
                        joint=int((rows0 >= empirical).all(axis=1).sum()), crossed=int(crossed[:n].sum())))
    return out


def summarize(items):
    result = {}
    for name in SPEC["group"]:
        rows0 = [t for t in items if t["group"] == name]
        arr = np.array([t["points"] for t in rows0])
        result[name] = dict(n=len(rows0), single_min=arr.min(axis=0).tolist(),
                            single_max=arr.max(axis=0).tolist(),
                            lower=np.min([t["lo"] for t in rows0], axis=0).tolist(),
                            upper=np.max([t["hi"] for t in rows0], axis=0).tolist(),
                            raw_failures=sum(t["raw_failed"] for t in rows0))
    return result


def run(base, out):
    saved = private_directory(out)
    b, r = [o.validate(read(o.OUT)) for o in (bg, rg)]
    market = omit.inputs(base)[1]
    a = omit.gram(market[:, 0, None], market[:, 1, None], None)[0]
    benchmark = b["benchmark"][1]
    scale = np.tile(benchmark["sd"], 2)
    require(peak(a/np.outer(scale, scale)-bg.os.block(benchmark["shape"])) < SPEC["crosschecks"],
            "Real series or calendar")
    target = coordinates(a)
    obs = np.array([coordinates(omit.gram(market[:, 0, None], market[:, 1, None], j)[0])
                    for j in range(len(market))])
    signs = 2*np.random.default_rng(SPEC["seed"]).integers(0, 2, (SPEC["draws"], HI, 4))-1
    summaries, histories, detail, breaches = [], {}, [], []
    ceilings = {g: np.full_like(obs, -np.inf) for g in SPEC["group"]}
    for tag, case, ir in load(base, b, r):
        require(ir.shape == (69, 4, 7) and peak(ir[:, 3, :2]) < 1e-12, "Collateral response")
        x, y = bg.og.lag.g.loads(ir, LO, HI)
        gram = omit.gram(x[:, :, :3], y[:, :, :3], None)
        if tag.startswith("B"):
            ref = np.array(case["components"][1])*np.outer(scale, scale)
            require(peak(gram-ref) < 1e-12, "Direct and published components")
            floor = margins(case["design"], ir)
            require(floor > 0, "B physical regime")
            group = "batch"
        else:
            floor = case["support"]["min_relevant"]
            group = "supported" if floor > 0 else "crossed"
        z = case["local"][1]
        sx = np.tile(z["sd"], 2)
        require(peak(gram.sum(axis=0)/np.outer(sx, sx)-bg.os.block(z["shape"])) < SPEC["crosschecks"],
                "Moments or lead order")
        points = coordinates(gram)
        lo, hi = envelope(points)
        ordinary = coordinates(gram.sum(axis=0))
        require(np.all(lo <= ordinary+1e-12) and np.all(hi >= ordinary-1e-12), "Cauchy")
        summaries.append(dict(tag=tag, group=group, floor=floor, raw_failed=case["raw_failed"],
                              points=points.tolist(), lo=lo.tolist(), hi=hi.tolist(), original=ordinary.tolist(),
                              q_weights=(gram[:, 1, 1]/gram[:, 1, 1].sum()).tolist()))
        for j in range(len(market)):
            gp = omit.gram(x[:, :, :3], y[:, :, :3], j)
            _, bound = envelope(coordinates(gp))
            ceilings[group][j] = np.maximum(ceilings[group][j], bound)
            detail.append(dict(tag=tag, omit=j, **dict(zip(KEYS, bound, strict=True))))
        if tag in SPEC["cases"]:
            histories[tag] = sample(tag, case, signs, x, y, ir, target, breaches)
        if case["id"] % 20 == 0:
            print(tag, group, flush=True)
    omitted = {}
    for group, cap in ceilings.items():
        omitted[group] = dict(largest=cap.max(axis=0).tolist(), smallest_gap=(obs-cap).min(axis=0).tolist(),
                              exceeded=(obs > cap).sum(axis=0).tolist())
    empirical = dict(full=target.tolist(), low=obs.min(axis=0).tolist(), high=obs.max(axis=0).tolist(),
                     positive=(obs > 0).sum(axis=0).tolist())
    record = dict(sha256_lf=fingerprints(FILES), plan=SPEC, keys=KEYS, empirical=empirical,
                  cases=summaries, groups=summarize(summaries), omit=omitted, finite=histories)
    detail2 = [dict(omit=j, **dict(zip(KEYS, v, strict=True))) for j, v in enumerate(obs)]
    tables = {"leave.csv": detail, "market.csv": detail2}
    if breaches:
        tables["crossed.csv"] = breaches
    finish(saved, record, tables)
    return validate(record)


def validate(v):
    check_hashes(v, FILES)
    b, r = [o.validate(read(o.OUT)) for o in (bg, rg)]
    require(v["plan"] == SPEC and tuple(v["keys"]) == KEYS and len(v["cases"]) == 132,
            "Design mismatch")
    cases = [("B", t) for t in b["cases"]]+[("R", t) for t in r["cases"]]
    ref = b["benchmark"][1]
    scale = np.tile(ref["sd"], 2)
    current = coordinates(bg.os.block(ref["shape"])*np.outer(scale, scale))
    require(peak(current-v["empirical"]["full"]) < 1e-10, "Market")
    for t, (tag, src) in zip(v["cases"], cases, strict=True):
        require(t["tag"] == tag+str(src["id"]) and t["raw_failed"] == src["raw_failed"], "Coverage")
        points = np.array(t["points"])
        if tag == "B":
            data = coordinates(np.asarray(src["components"][1])*np.outer(scale, scale))
            require(t["group"] == "batch" and t["floor"] > 0 and peak(points-data) < 1e-10, "Components")
        else:
            close(src["support"]["min_relevant"], t["floor"], 1e-12)
            require(t["group"] == ("supported" if t["floor"] > 0 else "crossed"), "Regime")
        z = src["local"][1]
        vec = np.tile(z["sd"], 2)
        w = np.asarray(t["q_weights"])
        require(w.shape == (3,) and min(w) > 0, "Quantity variance weights")
        close(w.sum(), 1., 1e-12)
        ratio = np.sqrt(w@(points[:, -1]**2))
        close(ratio, t["original"][-1], 1e-10)
        joint = (w*points[:, -1]/ratio)[:, None]*points[:, :-1]
        require(peak(joint.sum(axis=0)-t["original"][:-1]) < 1e-10 and
                peak(joint[:, 0]-z["contribution"]) < 1e-10, "Variance and sign decomposition")
        require(peak(coordinates(bg.os.block(z["shape"])*np.outer(vec, vec))-t["original"]) < 1e-10,
                "Aggregate")
        require(peak(points[:, 0]+points[:, 2]-points[:, 3]) < 1e-12, "Joint score")
        lo, hi = envelope(points)
        require(peak(lo-t["lo"]) < 1e-12 and peak(hi-t["hi"]) < 1e-12, "Bound")
    require(v["groups"] == summarize(v["cases"]) and list(v["finite"]) == SPEC["cases"], "Partition")
    for g in SPEC["group"]:
        omission = v["omit"][g]
        for j in range(len(KEYS)):
            gap = omission["smallest_gap"][j]
            require((gap > 0) == (omission["exceeded"][j] == SPEC["n"])
                    and gap >= v["empirical"]["low"][j]-omission["largest"][j]-1e-12, "Omissions")
    for k, history in v["finite"].items():
        require([t["n"] for t in history] == SPEC["stages"], "Short history sample size")
        for t in history:
            require(0 <= t["joint"] <= min(t["at_least"]) <= max(t["at_least"]) <= t["n"]
                    and max(t["positive"]) == t["n"] and (k == "R44" or not t["crossed"])
                    and np.min(np.diff(t["quantiles"], axis=0)) >= 0, "Short histories")
    return v


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--publish", action="store_true")
    opt = cli.parse_args()
    if opt.base or opt.out or opt.publish:
        require(opt.base and opt.out, "Supply base and out to replay")
        rec = run(opt.base, opt.out)
        if opt.publish:
            write_json(OUT, rec)
    else:
        rec = validate(read(OUT))
    for tag, t in rec["groups"].items():
        print(tag, t["n"], t["upper"])
