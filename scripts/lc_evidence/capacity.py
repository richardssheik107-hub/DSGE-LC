"""Outer compatibility test for effective capacity. No endogenous start decisions are estimated."""

import argparse
import calendar
import json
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
    mapped,
    measurement,
    months,
    private_directory,
    read,
    require,
)

DESIGN = HERE / "capacity_scope.json"
PLAN = read(DESIGN)
ROUTES = {
    "all": ("total_t", "util_pct"),
    "sc": ("sc_t", "sc_pct"),
    "mica": ("mica_t", "mica_pct"),
    "salt": ("salt_t", "salt_pct"),
}
EQUATIONS = ROOT / "docs/06_equation_chain.md"
FILES = [
    Path(__file__).resolve(),
    DESIGN,
    EQUATIONS,
    doc("measurement"),
    ROOT / "scripts/lc_phase1/设计.json",
    ROOT / "scripts/lc_phase1/project_test.py",
]
TOL = PLAN["check_tolerance"]


def vintages(home):
    final = measurement(home, "开工与产量.csv")
    history = measurement(home, "开工率版本.csv")
    keep = [x for x in final if x["reliable_pair"] == "True"]
    reliable = sorted([v for v in history if v["reliable_pair"] == "True"], key=lambda r: r["report"])
    require(all(x["final_period"] == "True" for x in reliable), "Provisional series")
    current = mapped(keep, "month")
    latest = {v["month"]: v for v in reliable}
    early = {v["month"]: v for v in reversed(reliable)}
    dates = months(*PLAN["period"])
    require(list(current) == dates == sorted(early), "Report coverage")
    for m in dates:
        require(current[m]["key"] == latest[m]["key"], "Vintage mismatch")
        for k, (a, b) in ROUTES.items():
            for name in (a, b):
                close(float(current[m][name]), float(latest[m][name]))
            y = float(current[m][a])
            u = float(current[m][b])
            close(y * 100 / (u + 0.5), float(current[m][k + "_lo_t"]))
            close(y * 100 / (u - 0.5), float(current[m][k + "_hi_t"]))
    single = [x for x in keep if x["key"] == PLAN["single_issue"]]
    require(
        [x["month"] for x in single] == months(single[0]["month"], single[-1]["month"]), "Internal time gap"
    )
    return {"latest": keep, "earliest": [early[k] for k in dates], "single": single}


def denominators(series, clock, route):
    q_name, u_name = ROUTES[route]
    factor = []
    for v in series:
        days = calendar.monthrange(*map(int, v["month"].split("-")))[1]
        factor.append(1 if clock == "monthly" else 30 / days)
    q = np.array([float(v[q_name]) for v in series]) * factor
    u = np.array([float(v[u_name]) for v in series])
    require(np.all((q > 0) & (u > 0.5) & (u < 99.5) & (np.rint(u) == u)), "Display units")
    return q, 100 * q / (u + 0.5), 100 * q / (u - 0.5)


def pair_bound(q, lo, hi, survival):
    # With immediate full productivity, the lowest feasible trajectory obeys
    # K_t = max(Q_t, (1-e)lo_t, a K_{t-1}). Test each historical lower bound.
    n = len(q)
    i, j = np.triu_indices(n)
    keep = survival ** (j - i)
    g = (lo[i] * keep - hi[j]) / (lo[i] * keep + hi[j])
    floor = q[i] * keep / hi[j] - 1
    score = np.maximum(g, floor)
    a = int(np.argmax(score))
    least_decay = max(0, float(np.max(1 - (hi[j[j > i]] / lo[i[j > i]]) ** (1 / (j[j > i] - i[j > i])))))
    return max(0, float(score[a])), int(i[a]), int(j[a]), least_decay


def cohort(n, g, survival):
    # M0 plus completions dated s=-R+1,...,n-1. Mature prehistory is
    # summarized by M0. For R=0 let M0 include date-zero completions.
    require(0 < survival <= 1 and all(0 < w <= 1 for w in g) and list(g) == sorted(g), "Transition domain")
    age = np.arange(n)
    start = 1 - len(g)
    lag = age[:, None] - np.arange(start, n)[None, :]
    weights = np.asarray([*g, 1.0])[np.clip(lag, 0, len(g))]
    cohorts = np.where(lag >= 0, weights * survival ** np.maximum(lag, 0), 0)
    return np.column_stack([survival**age, cohorts])


def direct_paths(solution, n, g, a):
    # Independent stock recursion, including the oldest cohort entering mature K.
    mature = solution[0]
    if g:
        initial = solution[1 : 1 + len(g)][::-1]
        pipeline = initial * a ** np.arange(len(g))
    trace = []
    for i in range(n):
        trace.append(mature + (pipeline @ g if g else 0))
        if i == n - 1:
            break
        if g:
            mature = a * (mature + pipeline[-1])
            pipeline = np.r_[solution[i + 1 + len(g)], pipeline[:-1] * a]
        else:
            mature = a * mature + solution[1 + i]
    return np.asarray(trace)


def minimize_error(q, lo, hi, survival, g):
    n = len(q)
    require(n >= 2 and np.all((q > 0) & (q <= lo) & (lo <= hi)), "Capacity intervals")
    matrix = cohort(n, g, survival)
    scale = float(np.median(q))
    a = matrix * scale
    # All LP rows normalized to dimensionless order unity.
    A = np.vstack(
        [
            np.c_[a / hi[:, None], -np.ones(n)],
            np.c_[-a / lo[:, None], -np.ones(n)],
            np.c_[-a / q[:, None], np.zeros(n)],
        ]
    )
    b = np.r_[np.ones(n), -np.ones(2 * n)]
    c = np.r_[np.zeros(matrix.shape[1]), 1.0]
    r = linprog(
        c,
        A_ub=A,
        b_ub=b,
        method="highs",
        options={"dual_feasibility_tolerance": 1e-9, "primal_feasibility_tolerance": 1e-9},
    )
    require(r.success, r.message)
    witness = r.x[:-1] * scale
    fitted = matrix @ witness
    check = direct_paths(witness, n, g, survival)
    dual = r.ineqlin.marginals
    min_e, i, j, least = pair_bound(q, lo, hi, survival)
    error = max(
        float((A @ r.x - b).max()),
        float((-r.x).max()),
        float(dual.max()),
        float((dual @ A - c).max()),
        abs(float(b @ dual - r.fun)),
        float(abs(check / fitted - 1).max()),
        min_e - r.fun,
    )
    if not g:
        error = max(error, abs(min_e - r.fun))
    require(error < TOL, "Primal/dual or transition mismatch")
    require(np.min(fitted[1:] / fitted[:-1]) >= survival - TOL, "Nonnegative starts")
    return (
        {
            "error": float(r.fun),
            "floor": min_e,
            "from_i": i,
            "to_j": j,
            "least_decay": least,
            "check": error,
        },
        fitted,
        witness,
        dual,
    )


def aggregation(table):
    v = {k: denominators(table, "monthly", k) for k in ROUTES}
    other = sum(v[k][1] for k in ROUTES if k != "all")
    rec = np.array([float(x["recycle_t"]) for x in table])
    require(np.all(rec >= 0), "Negative residual route output")
    limit = v["all"][2]
    # If even summed lower bounds exceed the all-sector upper, rounding cannot explain it.
    return [
        {
            "month": x["month"],
            "all_upper": h,
            "routes_lower": l,
            "recycling_output": r,
            "difference": h - l - r,
            "impossible_under_rounding": bool(h + TOL < l + r),
            "output_total_gap": float(x["sum_minus_total_t"]),
        }
        for x, h, l, r in zip(table, limit, other, rec, strict=True)
    ]


def joint_fit(table, clock, survival, g):
    # Four sets of free, nonnegative completions. The three reported route utilization
    # intervals leave only a residual amount of capacity for the recycling route.
    n = len(table)
    v = {k: denominators(table, clock, k) for k in ROUTES}
    rec = np.array([float(t["recycle_t"]) / float(t["total_t"]) for t in table]) * v["all"][0]
    scale = float(np.median(v["all"][0])) / 4
    a = cohort(n, g, survival) * scale
    maps = {
        key: np.kron(weights, a)
        for key, weights in zip(["sc", "mica", "salt", "recycle"], np.eye(4), strict=True)
    }
    maps["all"] = sum(maps.values())
    require(np.all(rec > 0), "Recycling volumes")
    matrices = [np.c_[-maps["recycle"] / rec[:, None], np.zeros(n)]]
    right = [-np.ones(n)]
    for k, (q, lo, hi) in v.items():
        b = maps[k]
        matrices.extend(
            [
                np.c_[b / hi[:, None], -np.ones(n)],
                np.c_[-b / lo[:, None], -np.ones(n)],
                np.c_[-b / q[:, None], np.zeros(n)],
            ]
        )
        right.extend([np.ones(n), -np.ones(n), -np.ones(n)])
    A = np.vstack(matrices)
    y = np.concatenate(right)
    c = np.r_[np.zeros(A.shape[1] - 1), 1.0]
    sol = linprog(
        c,
        A_ub=A,
        b_ub=y,
        method="highs",
        options={"dual_feasibility_tolerance": 1e-9, "primal_feasibility_tolerance": 1e-9},
    )
    require(sol.success, sol.message)
    z = sol.ineqlin.marginals
    gap = max(
        float(np.max(A @ sol.x - y)),
        float(np.max(-sol.x)),
        float(np.max(z)),
        float(np.max(z @ A - c)),
        abs(float(z @ y - sol.fun)),
    )
    require(gap < TOL, "Joint LP gap")
    paths = {k: m @ sol.x[:-1] for k, m in maps.items()}
    for k, x in zip(("sc", "mica", "salt", "recycle"), np.split(sol.x[:-1], 4), strict=True):
        require(np.max(abs(direct_paths(x * scale, n, g, survival) / paths[k] - 1)) < TOL, "Joint queues")
    return float(sol.fun), gap, paths


def residual_bound(table, clock, a):
    # For any monotone ramp, residual K_j >= a^(j-i) residual K_i.
    # residual_i >= (1-e)lo_all_i - (1+e)sum(hi_others_i), and >= recycling output.
    # residual_j <= (1+e)hi_all_j - (1-e)sum(lo_others_j). Eliminate the two stocks.
    v = {k: denominators(table, clock, k) for k in ROUTES}
    q, lo, hi = v["all"]
    other_hi = sum(v[k][2] for k in ROUTES if k != "all")
    other_lo = sum(v[k][1] for k in ROUTES if k != "all")
    rec = np.array([float(x["recycle_t"]) / float(x["total_t"]) for x in table]) * q
    i, j = np.triu_indices(len(q))
    retention = a ** (j - i)
    h = (hi - other_lo)[j]
    hs = (hi + other_lo)[j]
    v1 = (retention * (lo - other_hi)[i] - h) / (retention * (lo + other_hi)[i] + hs)
    v2 = (retention * rec[i] - h) / hs
    lower = np.maximum(v1, v2)
    z = np.argmax(lower)
    return {
        "residual_minimum": float(max(lower[z], 0.0)),
        "from_month": table[i[z]]["month"],
        "to_month": table[j[z]]["month"],
        "lower_kind": "output" if v2[z] > v1[z] else "difference",
        "retention": float(retention[z]),
        "residual_lower": float(rec[i[z]] if v2[z] > v1[z] else (lo - other_hi)[i[z]]),
        "residual_upper": float(h[z]),
        "lower_slope_magnitude": float(0 if v2[z] > v1[z] else (lo + other_hi)[i[z]]),
        "upper_slope": float(hs[z]),
    }


def joint_check(tables, results):
    joint = []
    witnesses = []
    for panel, table in tables.items():
        for clock in ("monthly", "thirty_days"):
            for k, delta in PLAN["depreciation"].items():
                for ramp, g in PLAN["ramp"].items():
                    e, gap, paths = joint_fit(table, clock, 1 - delta, g)
                    shared = {"panel": panel, "clock": clock, "decay": k, "ramp": ramp}
                    minimum = max(
                        o["min_error"] for o in results if all(o[name] == v for name, v in shared.items())
                    )
                    certificate = residual_bound(table, clock, 1 - delta)
                    require(e >= max(minimum, certificate["residual_minimum"]) - TOL, "Joint lower bound")
                    joint.append(
                        dict(
                            **shared,
                            min_error=e,
                            individual_lower_bound=minimum,
                            **certificate,
                            gap=gap,
                            extra_error=e - minimum,
                            rounding_enough=e <= TOL,
                        )
                    )
                    for i, row in enumerate(table):
                        witnesses.append(
                            dict(**shared, month=row["month"], **{k: x[i] for k, x in paths.items()})
                        )

    def scopes():
        for panel in tables:
            for clock in ("monthly", "thirty_days"):
                v = [z for z in joint if z["panel"] == panel and z["clock"] == clock]
                [base] = [z for z in v if z["decay"] == "synthetic" and z["ramp"] == "base"]
                yield (
                    panel + "/" + clock,
                    {
                        "programs": len(v),
                        "exact": sum(z["rounding_enough"] for z in v),
                        "extra_binding": sum(z["extra_error"] > TOL for z in v),
                        "min_pct": round(min(z["min_error"] for z in v) * 100, 5),
                        "synthetic_pct": round(base["min_error"] * 100, 5),
                        "synthetic_decay_residual_bound_pct": round(base["residual_minimum"] * 100, 5),
                        "months_at_residual_bound": [base["from_month"], base["to_month"]],
                        "max_pct": round(max(z["min_error"] for z in v) * 100, 5),
                    },
                )

    return joint, witnesses, dict(scopes())


def compute(home, out):
    directory = private_directory(out)
    tables = vintages(home)
    results = []
    paths = []
    cohorts = []
    agg = []
    for variant, table in tables.items():
        agg.extend([dict(panel=variant, **v) for v in aggregation(table)])
        for clock in ("monthly", "thirty_days"):
            for route in ROUTES:
                q, low, high = denominators(table, clock, route)
                for key, delta in PLAN["depreciation"].items():
                    for ramp, g in PLAN["ramp"].items():
                        common = {
                            "panel": variant,
                            "clock": clock,
                            "route": route,
                            "decay": key,
                            "ramp": ramp,
                        }
                        r, values, solution, dual = minimize_error(q, low, high, 1 - delta, g)
                        is_exact = r["error"] <= TOL
                        n = len(q)
                        results.append(
                            dict(
                                **common,
                                n=n,
                                delta=delta,
                                min_error=r["error"],
                                display_rounding_sufficient=is_exact,
                                check=r["check"],
                                pair_floor=r["floor"],
                                start=table[r["from_i"]]["month"] if r["floor"] > TOL else "",
                                end=table[r["to_j"]]["month"] if r["floor"] > TOL else "",
                                least_monthly_exit_no_ramp=r["least_decay"],
                            )
                        )
                        for i, row in enumerate(table):
                            paths.append(
                                dict(
                                    **common,
                                    month=row["month"],
                                    source=row["key"],
                                    vintage=row["report"],
                                    Q=q[i],
                                    lo=low[i],
                                    hi=high[i],
                                    witness_K=values[i],
                                    dual_upper=dual[i],
                                    dual_lower=dual[i + n],
                                    dual_physical=dual[i + 2 * n],
                                )
                            )
                        for i, x in enumerate(solution):
                            cohorts.append(
                                dict(
                                    **common,
                                    kind="completion" if i else "initial_mature",
                                    completion_time=i - len(g) if i else None,
                                    witness_t=x,
                                )
                            )

    def point(row):
        return {
            "needed_pct": round(row["min_error"] * 100, 5),
            "no_ramp_pair_floor_pct": round(row["pair_floor"] * 100, 5),
            "min_exit_if_direct_no_ramp_pct": round(row["least_monthly_exit_no_ramp"] * 100, 5),
        }

    def key(r):
        return "/".join(r[j] for j in ["panel", "clock", "route"])

    joint, witnesses, info = joint_check(tables, results)
    summary = {
        "sha256_lf": fingerprints(FILES),
        "simultaneous": info,
        "joint_max_gap": round(max(s["gap"] for s in joint), 12),
        "period": PLAN["period"],
        "panels": {
            k: {
                "n": len(v),
                "first": v[0]["month"],
                "last": v[-1]["month"],
                "vintages": sorted({x["key"] for x in v}),
                "all_route_lower_exceeds_total": sum(
                    z["impossible_under_rounding"] for z in agg if z["panel"] == k
                ),
                "printed_components_not_equal": sum(
                    z["output_total_gap"] != 0 for z in agg if z["panel"] == k
                ),
            }
            for k, v in tables.items()
        },
        "programs": len(results),
        "exact": sum(r["display_rounding_sufficient"] for r in results),
        "max_certificate_error": round(max(r["check"] for r in results), 12),
        "conditional_synthetic_timing": {
            key(r): point(r) for r in results if r["decay"] == "synthetic" and r["ramp"] == "base"
        },
        "range_pct": {
            key(r): [
                round(100 * f(y["min_error"] for y in results if key(y) == key(r)), 5) for f in (min, max)
            ]
            for r in results
            if r["decay"] == "synthetic" and r["ramp"] == "base"
        },
        "interpretation": "Counterfactual proxy only. Even the free completion schedule is weaker than equilibrium. Minimax error expands the Q/U interval, not percentage points of U. The minimum exit result assumes no ramp. Hypothetical service lives are not fitted.",
        "estimated_parameters": False,
        "estimated_effective_capacity": False,
        "changed_default_parameters": False,
        "local_replay": "python -m scripts.lc_evidence.capacity --home HOME --out NEW",
    }
    return finish(
        directory,
        summary,
        {
            "产能相容性.csv": results,
            "约束与对偶核验.csv": paths,
            "仅数学可行例_非实测投产.csv": cohorts,
            "路线合计核对.csv": agg,
            "四路线同时核对.csv": joint,
            "同时核对数学示例.csv": witnesses,
        },
    )


def verify():
    x = read(audit("capacity"))
    check_hashes(x, FILES)
    require(
        x["programs"] == len(x["panels"]) * 2 * len(ROUTES) * len(PLAN["depreciation"]) * len(PLAN["ramp"]),
        "Grid size",
    )
    require(
        x["max_certificate_error"] < TOL and x["joint_max_gap"] < TOL and not x["estimated_parameters"],
        "Scope or tolerances",
    )
    for row in x["simultaneous"].values():
        require(
            row["synthetic_pct"] + 1e-5 >= row["synthetic_decay_residual_bound_pct"], "Joint lower bound"
        )
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    require((args.home is None) == (args.out is None), "Supply both paths or neither")
    a = compute(args.home, args.out) if args.home else verify()
    print(json.dumps({k: a[k] for k in ("programs", "exact", "panels", "max_certificate_error")}))
