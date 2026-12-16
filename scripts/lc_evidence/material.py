"""What closed-market E25 can accommodate when use is an apparent residual."""

import argparse
import json
from calendar import monthrange
from datetime import date
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from .record import (
    HERE,
    ROOT,
    audit,
    check_hashes,
    close,
    doc,
    fingerprints,
    finish,
    intake,
    mapped,
    measurement,
    months,
    private_directory,
    read,
    require,
    rows,
)

SPEC = HERE / "material_scope.json"
PLAN = read(SPEC)
TOL = PLAN["tolerance"]
FILES = [
    SPEC,
    Path(__file__).resolve(),
    ROOT / "docs/06_equation_chain.md",
    ROOT / "model/dsge/parameters.py",
    doc("measurement"),
    doc("intake"),
    doc("trade_extra"),
]
FIRST = PLAN["origin"]
LAST = PLAN["windows"]["plus_rounded"]
REF = months(FIRST, LAST)


def bounds(q, d, U, a):
    """Sharp interval bounds for arbitrary starting stock inside each cap.

    Starting with [0,U0] and a permitted domestic fraction band [p,w],
    next endpoints before intersection are a*lo + Q - w*A and
    a*hi + Q - p*A. Failure happens only when the first exceeds
    U_next or the second lies below zero. Expanding these recursions
    gives the two families of weighted sums used below.
    """
    flows = len(q)
    require(0 < a <= 1 and flows == len(d) == len(U) - 1 and flows > 0, "Dimension")
    require(np.isfinite(q).all() and np.isfinite(d).all() and np.min(d) > 0 and np.min(q) >= 0, "Units")
    require(np.min(U) >= 0 and np.isfinite(U[0]), "Stock caps")
    l, u = -np.inf, np.inf
    il = iu = None
    req = 0.0
    first = None
    for i in range(flows):
        supply = need = 0.0
        for j in range(i + 1, flows + 1):
            supply = a * supply + q[j - 1]
            need = a * need + d[j - 1]
            lo = (supply - U[j]) / need
            hi = (supply + a ** (j - i) * U[i]) / need
            if lo > l:
                l, il = lo, (i, j)
            if hi < u:
                u, iu = hi, (i, j)
            if i == 0:
                req = max(req, (need - supply) / a**j)
                if first is None and hi < 1 - TOL:
                    first = j
    const = max(l, 0.0) <= min(u, 1.0) + TOL
    share = l <= 1 + TOL and u >= -TOL
    return {
        "lower": max(float(l), 0.0),
        "upper": float(u),
        "tight_lower": il,
        "tight_upper": iu,
        "full": l <= 1 + TOL and u >= 1 - TOL,
        "constant": const,
        "variable": share,
        "fraction_half_width": max(0.0, float(l - u) / 2) if share else None,
        "discard_only": max(0.0, float(1 - u)) if share else None,
        "symmetric_discrepancy": max(0.0, float(1 - u), float(l - 1)),
        "initial_floor": float(req),
        "first": first,
    }


def linear(q, d, U, a, kind):
    """Solve independently in levels. The variables are I_0:T, theta, radius."""
    require(kind in ("constant", "variable", "full", "symmetric"), "LP kind")
    n = len(q)
    scale = float(np.mean(q))
    q = np.array(q) / scale
    d = np.array(d) / scale
    limit = np.array(U) / scale
    M = np.zeros((n, n + 3))
    M[:, :n] += a * np.eye(n)
    M[:, 1 : n + 1] -= np.eye(n)
    # R=Q+M*I. Use R-theta*A in the band.
    B = M.copy()
    B[:, -2] = -d
    A = np.vstack([B, -B])
    A[:, -1] = -np.r_[d, d]
    b = np.r_[-q, q]
    if kind != "symmetric":
        A = np.vstack([A, M, -M])
        b = np.r_[b, d - q, q]
    dom = [(0, v if np.isfinite(v) else None) for v in limit] + [
        (0, 1) if kind in ("constant", "variable") else (1, 1),
        (0, 0) if kind == "constant" else (0, None),
    ]
    goal = np.zeros(n + 3)
    goal[-1] = 1
    res = linprog(
        goal,
        A_ub=A,
        b_ub=b,
        bounds=dom,
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if res.status == 2:
        require(kind != "symmetric", "Unbounded residual must be feasible")
        return None, None
    require(res.success and np.max(A @ res.x - b) < TOL, "LP certificate")
    w = res.x[:-2]
    theta = float(res.x[-2])
    f = (q + a * w[:-1] - w[1:]) / d
    require(
        np.max(abs(f - theta)) <= res.fun + TOL and w.min() >= -TOL and np.max(w - limit) < TOL,
        "LP witness",
    )
    if kind != "symmetric":
        require(f.min() >= -TOL and f.max() <= 1 + TOL, "Fractions")
    return float(res.fun), {"theta": theta, "inventory": w * scale, "fraction": f}


def verify_bounds(q, d, U, a, z):
    checks = []
    witness = None
    for x, y in [
        ("constant", 0.0 if z["constant"] else None),
        ("variable", z["fraction_half_width"]),
        ("full", z["discard_only"]),
        ("symmetric", z["symmetric_discrepancy"]),
    ]:
        val, path = linear(q, d, U, a, x)
        require((val is None) == (y is None), "Compare feasibility")
        if val is not None:
            close(val, y, TOL)
            checks.append(abs(val - y))
        if x == "symmetric":
            witness = path
    return float(max(checks)), witness


def observation_rank(n, g):
    # Map Q, N, S_0..S_T to the stacked input rows and constructed use.
    b = np.zeros((n, 3 * n + 1))
    for i in range(n):
        b[i, [i, n + i, 2 * n + i, 2 * n + i + 1]] = [1.0, 1.0, g, -1.0]
    operator = np.vstack([np.eye(3 * n + 1), b])
    identities = np.column_stack([-b, np.eye(n)])
    require(np.max(abs(identities @ operator)) < 1e-14, "Stock accounting")
    rank = int(np.linalg.matrix_rank(operator))
    require(rank == 3 * n + 1 and np.linalg.matrix_rank(identities) == n, "New independent observations")
    return {"primitive_rows": 3 * n + 1, "stacked_rows": 4 * n + 1, "rank": rank, "additional_rank": 0}


def ledger(home):
    j = mapped(measurement(home, "联合观察月表.csv"), "month")
    m = mapped(intake(home, "monthly_context.csv"), "month")
    path = home / "补采_贸易分国别/数据表/月度贸易对照.csv"
    tr = mapped(rows(path, read(doc("trade_extra"))["local_sha256"][path.name]), "month")
    stock = mapped(intake(home, "lc_inventory.csv"), "date")
    dates = sorted(date.fromisoformat(t) for t in stock)
    result = []
    for i, t in enumerate(REF):
        x, y, r = j[t], m[t], tr[t]
        dt = date.fromisoformat(t + "-01")
        end = dt.replace(day=monthrange(dt.year, dt.month)[1])
        prior = max(z for z in dates if z <= end)
        near = min(dates, key=lambda z: (abs((z - end).days), z))
        require(prior.isoformat() == y["inventory_on"] and prior.isoformat()[:7] == t, "Stock date")
        raw = {
            "month": t,
            "previous": prior.isoformat(),
            "closest": near.isoformat(),
            "previous_age": (end - prior).days,
            "closest_age": (end - near).days,
        }
        for label, point in [("previous", prior), ("closest", near)]:
            s = stock[point.isoformat()]
            for field in ("stock_t", "smelter_t"):
                raw[label + "_" + field] = float(s[field])
                if label == "previous":
                    close(float(s[field]), float(y[field]))
            require(0 <= float(s["smelter_t"]) <= float(s["stock_t"]), "Inventory")
        close(float(x["Q_book"]), float(y["lc_output_t"]))
        net = float(y["M_t"]) - float(y["X_t"])
        close(net, float(r["supplement_net_calculated_t"]))
        close(net, float(y["net_calc_t"]))
        require(
            y["trade_source"]
            == r["supplement_source"]
            == ("SMM_20251020_rounded_t" if t == LAST else "book_20251016"),
            "Coverage",
        )
        if t != LAST:
            close(net, float(x["N"]))
        else:
            require(not x["N"] and not x["D_book"] and not x["D_case"], "Keep extra release separate")
        if i and t != LAST:
            diff = raw["previous_stock_t"] - result[-1]["previous_stock_t"]
            close(diff, float(x["dI"]))
            for source in PLAN["production"]:
                close(float(x["Q_" + source]) + net - diff, float(x["D_" + source]))
        un = float(r["un_M_t"]) - float(r["un_X_t"]) if r["un_M_t"] and r["un_X_t"] else None
        require((un is not None) == (t <= PLAN["windows"]["un_overlap"]), "World window")
        raw.update(
            book=float(x["Q_book"]),
            case=float(x["Q_case"]),
            net=net,
            world=un,
            source=y["trade_source"],
            world_M_est=r["un_M_estimated"],
            world_X_est=r["un_X_estimated"],
        )
        result.append(raw)
    return result


def solve_one(v, window, production, snapshot, decay, cap):
    stop = REF.index(PLAN["windows"][window])
    part = v[: stop + 1]

    def vector(k):
        return np.array([r[k] for r in part], float)

    a, g = PLAN["decay"][decay]
    S = vector(snapshot + "_stock_t")
    net = vector("world" if window == "un_overlap" else "net")[1:]
    q = vector(production)[1:]
    d = q + net + g * S[:-1] - S[1:]
    U = {
        "zero": np.zeros_like(S),
        "smelter": vector(snapshot + "_smelter_t"),
        "total": S,
        "initial_only": np.r_[S[0], np.full(stop, np.inf)],
    }[cap]
    z = bounds(q, d, U, a)
    check, witness = verify_bounds(q, d, U, a, z)
    if a == g == 1 and cap in ("total", "initial_only"):
        close(z["initial_floor"], max(0.0, float(np.max(np.cumsum(net) - S[1:]) + S[0])), TOL)
    label = {"window": window, "production": production, "snapshot": snapshot, "decay": decay, "cap": cap}
    records = []
    for j, t in enumerate(REF[1 : stop + 1]):
        records.append(
            {
                **label,
                "month": t,
                "Q": q[j],
                "net": net[j],
                "survey_lag": S[j],
                "survey": S[j + 1],
                "apparent": d[j],
                "cum_deficit": float(np.sum(d[: j + 1] - q[: j + 1])),
                "cap_previous": U[j] if np.isfinite(U[j]) else None,
                "cap": U[j + 1] if np.isfinite(U[j + 1]) else None,
                "start_witness": witness["inventory"][j],
                "end_witness": witness["inventory"][j + 1],
                "domestic_ratio_witness": witness["fraction"][j],
            }
        )

    def interval(pair):
        return f"{REF[pair[0] + 1]}..{REF[pair[1]]}" if pair else ""

    stats = {
        **label,
        "n": stop,
        "nets_positive": int(sum(net > 0)),
        "net_fraction": float(net.sum() / d.sum()),
        "full": bool(z["full"]),
        "constant": bool(z["constant"]),
        "variable": bool(z["variable"]),
        "first_insufficient_origin": REF[z["first"]] if z["first"] else None,
        "required_opening_over_survey": z["initial_floor"] / float(S[0]),
        "unavoidable_cumulative_over_use": float(max(0.0, (d.sum() - q.sum() - U[0]) / d.sum())),
        "theta_lower": z["lower"],
        "theta_upper": min(z["upper"], 1.0),
        "lower_period": interval(z["tight_lower"]),
        "upper_period": interval(z["tight_upper"]),
        "symmetric_discrepancy": z["symmetric_discrepancy"],
        "discard_only": z["discard_only"],
        "fraction_half_width": z["fraction_half_width"],
        "LP_gap": check,
    }
    return stats, records


def compute(home, out):
    dest = private_directory(out)
    v = ledger(home)
    summary = []
    details = []
    for params in product(*(PLAN[k] for k in ["windows", "production", "snapshots", "decay", "caps"])):
        z, local = solve_one(v, *params)
        details.extend(local)
        summary.append(z)
    examples = [
        x
        for x in summary
        if x["production"] == "book"
        and x["snapshot"] == "previous"
        and (
            x["decay"] == "lossless"
            and (x["cap"] == "total" or x["window"] == "book")
            or x["cap"] == "total"
            and x["window"] == "book"
        )
    ]
    groups = []
    for s in PLAN["caps"]:
        g = [z for z in summary if z["cap"] == s]
        groups.append(
            {
                "cap": s,
                "n": len(g),
                **{k: sum(z[k] for z in g) for k in ["full", "constant", "variable"]},
                "min_radius": min(z["symmetric_discrepancy"] for z in g),
                "max_radius": max(z["symmetric_discrepancy"] for z in g),
            }
        )
    receipt = {
        "sha256_lf": fingerprints(FILES),
        "spec": PLAN,
        "monthly_stocks": len(v),
        "snapshots_changed": sum(x["closest"] != x["previous"] for x in v),
        "max_age_days": max(x["previous_age"] for x in v),
        "world_flagged_rows": {
            f: sum(str(x[f]).lower() == "true" for x in v[1:] if x["world"] is not None)
            for f in ("world_M_est", "world_X_est")
        },
        "observations": {k: observation_rank(REF.index(t), 1.0) for k, t in PLAN["windows"].items()},
        "examples": examples,
        "counts": groups,
        "scenarios": len(summary),
        "LPs": 4 * len(summary),
        "max_LP_gap": max(z["LP_gap"] for z in summary),
        "physical_imports_added_to_model": False,
        "identified_actual_use": False,
        "independent_demand_measurement": False,
        "estimated": False,
        "conclusion": "Compatibility of a constructed apparent-use statistic with a closed quantity equation, conditional on the stated stock caps only. A discrepancy neither estimates actual demand nor rejects the entire model.",
    }
    return finish(
        dest, receipt, {"贸易与存量时点.csv": v, "物量条件边界.csv": summary, "可行见证与差额.csv": details}
    )


def verify():
    r = read(audit("material"))
    check_hashes(r, FILES)
    require(
        r["spec"] == PLAN and r["monthly_stocks"] == 28 and r["LPs"] == 768 and r["scenarios"] == 192,
        "Plan",
    )
    require(r["max_LP_gap"] < TOL and sum(d["n"] for d in r["counts"]) == 192, "Verification")
    for k, t in PLAN["windows"].items():
        require(r["observations"][k] == observation_rank(REF.index(t), 1.0), "Rank")
    for d in r["examples"]:
        require(d["n"] == REF.index(PLAN["windows"][d["window"]]), "Panel")
        require(d["constant"] == (d["theta_lower"] <= d["theta_upper"] + TOL), "Constant bridge")
        require(d["full"] == (d["symmetric_discrepancy"] <= TOL), "Closed bridge")
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--home", type=Path)
    cli.add_argument("--out", type=Path)
    a = cli.parse_args()
    require(bool(a.home) == bool(a.out), "Provide both paths")
    report = compute(a.home, a.out) if a.home else verify()
    print(json.dumps(report["counts"]))
