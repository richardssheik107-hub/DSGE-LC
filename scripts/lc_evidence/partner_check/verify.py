"""Independent checks with non-overlap graphs, linear programs and input snapshots."""

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def eq(a, b, tol=3e-7):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=tol)


def crosscheck(vals):
    # To keep a single factor, remove at least one endpoint of each disjoint pair.
    n = len(vals)
    edges = []
    for i, j in combinations(range(n), 2):
        a, b = vals[i]
        c, d = vals[j]
        if a > d or b < c:
            p = np.zeros(n)
            p[[i, j]] = 1
            edges.append(p)
    if not edges:
        return 0
    opt = milp(
        np.ones(n),
        integrality=np.ones(n),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(np.stack(edges), 1, np.inf),
        options={"mip_rel_gap": 0.0, "time_limit": 90},
    )
    assert opt.success and opt.mip_gap < 1e-9, opt.message
    keep = [vals[i] for i in range(n) if opt.x[i] < 0.5]
    assert max(x[0] for x in keep) <= min(x[1] for x in keep) + 1e-12
    eq(len(keep) + opt.fun, n)
    return round(opt.fun)


def run(base, folder):
    v = load(folder / "汇总.json")
    plan = load(ROOT / "scope.json")
    assert v["script"] == sha(ROOT / "reconcile.py")
    assert v["scope"] == sha(ROOT / "scope.json") and plan["anchor"] == v["commit"]
    assert all(sha(folder / t) == v["files"][t]["sha256"] for t in v["files"])
    assert sha(Path(__file__)) != v["script"]
    if folder.name == "正式复算" and (ROOT / "核验结果").exists():
        pilot = load(ROOT / "核验结果" / "汇总.json")
        assert pilot["script"] == sha(ROOT / "reconcile_pilot.py")
        assert (
            pilot["files"] == v["files"]
            and pilot["origins"] == v["origins"]
            and pilot["valuation"] == v["valuation"]
        )
    old = base / "40_贸易货值与预算"
    for name in ("monthly_values.csv", "timing_bounds.csv"):
        assert sha(old / name) == v["inputs"]["40_贸易货值与预算/" + name]
    ledger = pd.read_csv(old / "monthly_values.csv", float_precision="round_trip")
    fx = ledger[(ledger.source == "un") & (ledger.fx_type == "mean")].pivot(
        index="month", columns="price_type", values="quote"
    )
    money = (
        ledger[(ledger.source == "un") & (ledger.fx_type == "mean") & (ledger.price_type == "battery")]
        .set_index("month")
        .fx
    )
    assert len(money) == 60
    bounds = pd.read_csv(old / "timing_bounds.csv", float_precision="round_trip")
    ranges = bounds[(bounds.source == "un") & (bounds.lookback == 0)].set_index("month")
    partner = base.parent / "补采_贸易分国别" / "数据表" / "分国别与世界合计.csv"
    assert sha(partner) == v["inputs"][partner.name]
    data = pd.read_csv(partner, float_precision="round_trip")
    raw = data[data.flow == "M"].copy()
    wr = raw[raw.partner == 0].set_index("month")
    by = raw[raw.partner != 0].copy()
    assert len(by) == 424 and len(wr) == 60
    pair = by[by.partner.isin((32, 152))]
    assert len(pair) == 120 and pair.isReported.all() and not pair.isNetWgtEstimated.any()
    eq(pair.netWgt, pair.altQty, 0)
    lohi = pd.read_csv(folder / "计价范围.csv", float_precision="round_trip").set_index(
        ["quantity", "month", "mode", "grade"]
    )
    changes = pd.read_csv(folder / "单位货值逐期分解.csv", float_precision="round_trip").set_index(
        ["quantity", "scope", "month"]
    )
    orig = pd.read_csv(folder / "来源构成.csv", float_precision="round_trip").set_index(
        ["quantity", "month"]
    )
    V = by.pivot(index="month", columns="partner", values="primaryValue").fillna(0)
    b = V.columns
    [b.get_loc(152), b.get_loc(32)]
    G = np.eye(3)[[0 if j == 152 else 1 if j == 32 else 2 for j in b]]
    changes = changes.sort_index()
    orig = orig.sort_index()
    lohi = lohi.sort_index()
    x = money.to_numpy()
    lp = 0
    hit = 0
    for k in ("netWgt", "altQty"):
        Q = by.pivot(index="month", columns="partner", values=k).fillna(0) / 1000
        assert Q.index.equals(money.index) and Q.columns.equals(b)
        M = Q.to_numpy() @ G
        H = V.to_numpy() @ G
        P = H / M
        W = M / M.sum(1)[:, None]
        W0 = M[:12].sum(0) / M[:12].sum()
        U = wr.primaryValue.to_numpy() * 1000 / wr[k].to_numpy()
        tiny = U - H.sum(1) / M.sum(1)
        prev = orig.loc[k]
        eq(prev.cny, U * x)
        eq(prev.core_share, W[:, 0] + W[:, 1])
        eq(prev.fixed_2020, (P @ W0 + tiny) * x)
        eq(prev.within_other_china, Q[156] / Q.sum(axis=1))
        for pooled, tons, amount in (("three", M, H), ("unpooled", Q.to_numpy(), V.to_numpy())):
            u = np.divide(amount, tons, out=np.zeros_like(amount), where=tons > 0)
            w = tons / tons.sum(1)[:, None]
            p = amount.sum(1) / tons.sum(1)
            common = (tons[1:] > 0) & (tons[:-1] > 0)
            xbar = (x[1:] + x[:-1]) / 2
            ubar = (p[1:] + p[:-1]) / 2

            # Bilinear terms evaluated as averages of the two paths through the 2x2 grid.
            def agg(weights, prices, common=common):
                return ((weights * prices) * common).sum(1)

            a = agg(w[:-1], u[:-1])
            z = agg(w[1:], u[1:])
            i = agg(w[1:], u[:-1])
            j = agg(w[:-1], u[1:])
            price = (j - a + z - i) * xbar / 2
            share = (i - a + z - j) * xbar / 2 - ubar * (np.diff(w, axis=0) * common).sum(1) * xbar
            q = changes.loc[(k, pooled)].sort_index()
            eq(q.within, price)
            eq(q.mix, share)
            eq(q.other, np.diff(p) * xbar - price - share)
            eq(q.fx, ubar * np.diff(x))
            eq(q.change, np.diff(U * x))
            eq(q["round"], np.diff(tiny * x))
            assert q.error.abs().max() < 1e-7
        for i, m in enumerate(money.index):
            for mode in ["core", "all3", "observed"]:
                if mode == "observed":
                    low = high = U[i]
                else:
                    cons = [[1, 1, 1]]
                    values = [1]
                    if mode == "core":
                        cons.append([0, 0, 1])
                        values.append(W[i, 2])
                    ans = []
                    for sign in (1, -1):
                        r = linprog(P[i] * sign, A_eq=cons, b_eq=values, bounds=(0, 1), method="highs")
                        assert r.success
                        ans.append(r.fun * sign + tiny[i])
                        lp += 1
                    low, high = ans
                for grade in plan["grades"]:
                    t = lohi.loc[(k, m, mode, grade)]
                    target = fx.loc[m, grade]
                    qr = ranges.loc[m]
                    eq([t.low, t.high], [low * x[i], high * x[i]])
                    eq(
                        [t.factor_lo, t.factor_hi],
                        [low * qr.fx_min / qr.quote_high, high * qr.fx_max / qr.quote_low],
                        1e-11,
                    )
                    eq(t.min_gap, max(0, low * x[i] - target, target - high * x[i]))
                    assert t.outside == int(t.min_gap > 1e-7)
                    assert t.flex_outside == int(t.factor_lo > 1 or t.factor_hi < 1)
                    hit += 1
    cert = []
    for t in v["origins"]:
        k = t["quantity"]
        w = t["window"]
        start, end = plan["windows"][w]
        valid = wr.loc[start:end]
        both = pair[pair.month.between(start, end)]
        sub = by[by.month.between(start, end)]
        eq(t["core_share"], both[k].sum() / sub[k].sum(), 1e-12)
        eq(t["core_value_share"], both.primaryValue.sum() / valid.primaryValue.sum(), 1e-12)
        for model in ("three", "unpooled"):
            sample = changes.loc[(k, model)].sort_index().loc[start:end]
            sample = sample[sample.index > start]
            assert len(sample) == t["n"] - 1
            for col, r in t[model]["abs_mean"].items():
                eq(sample[col].abs().mean(), r)
        for mode in ("observed", "core", "all3"):
            cells = [f for f in t["bounds"] if f["mode"] == mode]
            series = [lohi.loc[(k, m, mode, "battery")] for m in valid.index]
            val = crosscheck([(r.factor_lo, r.factor_hi) for r in series])
            assert all(g["scale_unavoidable"] == val for g in cells)
            for g in cells:
                zz = [lohi.loc[(k, m, mode, g["grade"])] for m in valid.index]
                assert g["outside"] == sum(r.outside for r in zz)
                assert g["flex_outside"] == sum(r.flex_outside for r in zz)
                eq(g["mean_gap_min"], np.mean([r.min_gap for r in zz]))
            cert.append([k, w, mode, val])
    # Rebuild all leave-one and moving-window checks from statistical values and volumes.
    total = 0
    for name in ["逐一留出.csv", "滚动十二个月.csv"]:
        for r in records(folder / name):
            start, end = plan["windows"][r["window"]]
            if "start" in r:
                start, end = r["start"], r["end"]
            m = ledger[
                (ledger.source == r["source"])
                & (ledger.price_type == r["grade"])
                & (ledger.fx_type == "mean")
                & ledger.month.between(start, end)
                & (ledger.month != r.get("omitted", ""))
            ]
            amt = (m.input_m - m.input_x) * m.fx
            delta = m.quote * (m.m_t - m.x_t) - amt
            assert len(m) == int(r["n"])
            eq(
                [float(r[z]) for z in ("signed", "absolute", "median", "cancellation")],
                [
                    delta.sum() / amt.sum(),
                    delta.abs().sum() / amt.sum(),
                    (delta.abs() / amt).median(),
                    1 - abs(delta.sum()) / delta.abs().sum(),
                ],
                1e-10,
            )
            total += 1
    assert total == 1110 and hit == 1080 and lp == 480 and len(cert) == 18
    return {
        "verified_summary": sha(folder / "汇总.json"),
        "verification_script": sha(Path(__file__)),
        "partner_rows": len(by),
        "reported_core_weights": len(pair),
        "LP_extrema": lp,
        "intervals_checked": hit,
        "changes_checked": len(changes),
        "drop_one_and_rolling_checks": total,
        "incompatibility_graphs": cert,
        "message": "PASS on archived inputs and stated accounting checks only.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=ROOT.parent)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    checks = run(args.base, args.out)
    print(checks)
    target = args.out / "独立检查.json"
    if target.exists():
        assert checks == load(target)
    else:
        with target.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(checks, f, indent=2, ensure_ascii=False)
            f.write("\n")
