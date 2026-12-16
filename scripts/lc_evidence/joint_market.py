"""Simultaneous price and material bounds on the same unobserved inventory."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import product
from math import isfinite
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from . import carry
from . import material as mat
from .record import (
    HERE,
    audit,
    check_hashes,
    fingerprints,
    finish,
    mapped,
    measurement,
    private_directory,
    read,
    require,
)

SPEC = HERE / "joint_market_scope.json"
PLAN = read(SPEC)
FILES = list(
    dict.fromkeys(
        [
            *mat.FILES,
            *carry.FILES,
            HERE / "material.py",
            audit("material"),
            HERE / "carry.py",
            audit("carry"),
            SPEC,
            Path(__file__).resolve(),
        ]
    )
)


def cut(p, f, a, b):
    require(all(isfinite(x) and x > 0 for x in (p, f, a, b)), "Price bounds")
    return 1e4 * max(0.0, (p - a * b * f) / (p + a * b * f))


def select(group, day, target, p):
    # Never choose replacement contracts using volume, flags, prices or fit.
    days = [r for r in group if r["expiry_rule_proxy"] > day]
    left = [r for r in days if r["expiry_rule_proxy"] <= target]
    right = [r for r in days if r["expiry_rule_proxy"] >= target]
    require(day < target and len({r["expiry_rule_proxy"] for r in days}) == len(days), "Monthly calendar")
    v = {
        "day": day,
        "target": target,
        "P": p,
        "n_live": len(days),
        "lo": "",
        "hi": "",
        "lo_end": "",
        "hi_end": "",
        "lo_age": "",
        "hi_age": "",
        "lo_flag": "",
        "hi_flag": "",
        "lo_close": None,
        "lo_settle": None,
        "hi_close": None,
        "hi_settle": None,
        "lo_volume": None,
        "hi_volume": None,
        "Fmax": None,
        "status": "no_pair",
    }
    if not group or not p:
        v["status"] = "missing_joint_date"
        return v
    if not left or not right:
        return v
    lo = max(left, key=lambda r: r["expiry_rule_proxy"])
    hi = min(right, key=lambda r: r["expiry_rule_proxy"])
    for side, r in [("lo", lo), ("hi", hi)]:
        dur = carry.days(day, r["expiry_rule_proxy"])
        require(r["trade_date"] == day and dur == int(r["calendar_days_left"]), "Quote timing")
        v[side] = r["contract"]
        v[side + "_end"] = r["expiry_rule_proxy"]
        v[side + "_age"] = dur
        v[side + "_volume"] = int(r["volume"])
        v[side + "_close"] = float(r["close_price"])
        v[side + "_settle"] = float(r["settlement_price"]) if r["settlement_price"] else None
        v[side + "_flag"] = r["settlement_flag"]
    if any(r["settlement_flag"] != "in_range" for r in (lo, hi)):
        v["status"] = "settle_flag"
    elif min(v["lo_volume"], v["hi_volume"]) <= 0:
        v["status"] = "inactive"
    else:
        prices = [v[k] for k in ("lo_close", "lo_settle", "hi_close", "hi_settle")]
        require(all(p and isfinite(p) and p > 0 for p in prices), "Positive")
        v["Fmax"] = max(prices)
        v["status"] = "observed"
    return v


def quotes(home, ledger):
    market = carry.gfex(home, "market.csv")
    prices = mapped(measurement(home, "daily_local.csv", "计算结果"), "date")
    grouped = defaultdict(list)
    for r in market:
        grouped[r["trade_date"]].append(r)
    common = sorted(t for t in grouped if t in prices and prices[t]["P"] and t <= mat.LAST + "-30")
    last = {t[:7]: t for t in common}
    require(sorted(last) == mat.REF[1:], "Last common date series")
    masks = {}
    for mode in PLAN["dates"]:
        x = {r["month"]: r["previous"] for r in ledger} if mode == "survey" else last
        selected = {}
        for i, month in enumerate(mat.REF[1:-1], 1):
            day = x[month]
            target = x[mat.REF[i + 1]]
            p = prices.get(day, {}).get("P")
            selected[month] = {
                "mode": mode,
                "month": month,
                "survey": ledger[i]["previous"],
                "offset_days": carry.days(ledger[i]["previous"], day),
                **select(grouped.get(day, []), day, target, float(p) if p else None),
            }
        masks[mode] = selected
    return masks


def single_intervals(q, d, U, a, pins):
    """Each dated upper cap only enters one endpoint of each bound."""
    base = mat.bounds(q, d, U, a)
    ends = {}
    for i in pins:
        new = np.array(U)
        new[i] = 0.0
        v = mat.bounds(q, d, new, a)
        ends[i] = (v["lower"], min(1.0, v["upper"]))
    return (base["lower"], min(1.0, base["upper"])), ends


def exclusions(base, endpoints):
    """Fewest date restrictions to relax, leaving all data in the panel.

    A constant fraction survives any subset iff it lies in the intersection
    of all its single-date intervals and the base band. Maximal coverage of
    closed intervals occurs at a left endpoint (including the base lower).
    """
    low, high = base
    if low > high + mat.TOL:
        return None
    targets = [low] + [v[0] for v in endpoints.values() if low <= v[0] <= high + mat.TOL]
    omitted = min(
        (
            tuple(j for j, (l, h) in endpoints.items() if l > x + mat.TOL or h < x - mat.TOL)
            for x in targets
        ),
        key=lambda k: (len(k), k),
    )
    return omitted


def integer_check(q, d, U, a, pins):
    """A separate level MILP. Only the price restrictions have binary relaxations."""
    n = len(q)
    nvar = n + 2 + len(pins)
    w = float(np.mean(q))
    z = np.zeros(nvar)
    z[n + 2 :] = 1.0
    eq = np.zeros((n, nvar))
    eq[:, :n] = -a * np.eye(n)
    eq[:, 1 : n + 1] += np.eye(n)
    eq[:, n + 1] = d / w
    constraints = [LinearConstraint(eq, q / w, q / w)]
    if len(pins):
        M = np.zeros((len(pins), nvar))
        for k, i in enumerate(pins):
            M[k, i] = 1.0
            M[k, n + 2 + k] = -U[i] / w
        constraints.append(LinearConstraint(M, -np.inf, 0.0))
    res = milp(
        z,
        integrality=z.astype(int),
        bounds=Bounds(np.zeros(nvar), np.r_[U / w, 1.0, np.ones(len(pins))]),
        constraints=constraints,
        options={"mip_rel_gap": 0.0},
    )
    if res.status == 2:
        return None
    require(
        res.success and abs(res.fun - round(res.fun)) < 1e-6 and np.max(abs(eq @ res.x - q / w)) < 1e-7,
        "Price MILP certificate",
    )
    return round(res.fun)


def frontier(source, quotes, rules, cache):
    window, production, cap, mode, decay, b = rules
    label = {
        "window": window,
        "production": production,
        "cap": cap,
        "mode": mode,
        "decay": decay,
        "q_ub": b,
    }
    a, g = mat.PLAN["decay"][decay]
    end = mat.REF.index(mat.PLAN["windows"][window])
    months = mat.REF[: end + 1]

    def series(field):
        return np.array([r[field] for r in source[: end + 1]], float)

    S = series("previous_stock_t")
    q = series(production)[1:]
    net = series("world" if window == "un_overlap" else "net")[1:]
    d = q + net + g * S[:-1] - S[1:]
    U = S if cap == "total" else series("previous_smelter_t")
    breaks = np.zeros(end + 1)
    for j, t in enumerate(months):
        v = quotes[mode].get(t)
        if v is not None and v["Fmax"] is not None:
            breaks[j] = cut(v["P"], v["Fmax"], a, b)
    budget = sorted({*PLAN["error_bp"], *breaks.tolist()})
    base, ends = single_intervals(q, d, U, a, np.flatnonzero(breaks > 0))
    results = []
    prev = None
    entry = None
    for e in budget:
        restricted = np.flatnonzero(breaks > e)
        Ue = np.array(U)
        Ue[restricted] = 0
        key = (window, production, cap, decay, tuple(restricted))
        if key not in cache:
            z = mat.bounds(q, d, Ue, a)
            gap, _ = mat.verify_bounds(q, d, Ue, a, z)
            bands = {int(i): ends[i] for i in restricted}
            rejections = exclusions(base, bands)
            k = integer_check(q, d, U, a, restricted)
            require(
                k == (len(rejections) if rejections is not None else None),
                "Endpoint method versus integer program",
            )
            require((k == 0) == z["constant"], "Same endpoints")
            singles = sum(lo > hi + mat.TOL for lo, hi in bands.values())
            cache[key] = (z, gap, k, singles, rejections)
        z, gap, k, singles, rejections = cache[key]
        if z["constant"] and entry is None:
            entry = e
        if prev:
            require(
                z["lower"] <= prev["lower"] + 1e-10 and z["upper"] >= prev["upper"] - 1e-10, "Nested sets"
            )
        prev = z
        results.append(
            {
                **label,
                "error_bp": float(e),
                "grid": e in PLAN["error_bp"],
                "n": end,
                "price_months": sum(
                    t in quotes[mode] and quotes[mode][t]["Fmax"] is not None for t in months
                ),
                "forced_zero": len(restricted),
                "dates": " ".join(months[i] for i in restricted),
                "theta_lower": z["lower"],
                "theta_upper": min(1.0, z["upper"]),
                "constant": bool(z["constant"]),
                "relax_at_least": k,
                "blocking_single_dates": singles,
                "a_minimum_set": " ".join(months[j] for j in rejections)
                if rejections is not None
                else None,
                "full": bool(z["full"]),
                "variable": bool(z["variable"]),
                "half_width": z["fraction_half_width"],
                "symmetric_discrepancy": z["symmetric_discrepancy"],
                "lp_gap": gap,
            }
        )
    require(results[-1]["forced_zero"] == 0, "Unrestricted comparator")
    return results, {
        **label,
        "min_quote_bp": entry,
        "entry_possible": entry is not None,
        "no_price_lower": results[-1]["theta_lower"],
        "no_price_upper": results[-1]["theta_upper"],
        "strict_lower": results[0]["theta_lower"],
        "strict_upper": results[0]["theta_upper"],
        "strict_half_width": results[0]["half_width"],
        "strict_zero": results[0]["forced_zero"],
        "strict_minimum_relaxations": results[0]["relax_at_least"],
        "strict_blocking_single_dates": results[0]["blocking_single_dates"],
        "min_bp_with_one_exception": next(
            (
                d["error_bp"]
                for d in results
                if d["relax_at_least"] is not None and d["relax_at_least"] <= 1
            ),
            None,
        ),
        "price_months": results[0]["price_months"],
    }


def compute(home, out):
    target = private_directory(out)
    mat.verify()
    carry.verify()
    v = mat.ledger(home)
    panels = quotes(home, v)
    quotes_used = [r for mode in panels.values() for r in mode.values()]
    cache = {}
    rows = []
    crossings = []
    for rules in product(
        *(PLAN[k] for k in ["windows", "production", "stock_caps", "dates", "decay", "q_upper"])
    ):
        seg, entry = frontier(v, panels, rules, cache)
        rows.extend(seg)
        crossings.append(entry)
    counts = []
    for mode, e in product(PLAN["dates"], PLAN["error_bp"]):
        g = [r for r in rows if r["mode"] == mode and r["error_bp"] == e]
        counts.append(
            {
                "mode": mode,
                "bp": e,
                "cases": len(g),
                "full": sum(r["full"] for r in g),
                "constant": sum(r["constant"] for r in g),
                "variable": sum(r["variable"] for r in g),
                "constant_allow_one_exception": sum(
                    r["relax_at_least"] is not None and r["relax_at_least"] <= 1 for r in g
                ),
            }
        )

    def primary(z):
        return (
            z["window"] == "book" and z["production"] == "book" and z["cap"] == "total" and z["q_ub"] == 1
        )

    examples = [z for z in crossings if primary(z)]
    ref = [
        {k: v for k, v in z.items() if k not in ("dates", "a_minimum_set")}
        for z in rows
        if primary(z) and z["grid"] and z["decay"] == "lossless"
    ]
    r = {
        "spec": PLAN,
        "sha256_lf": fingerprints(FILES),
        "calendar": {
            k: dict(sorted(Counter(row["status"] for row in v.values()).items())) for k, v in panels.items()
        },
        "families": len(crossings),
        "breakpoint_rows": len(rows),
        "independent_programs": len(cache) * 4,
        "mixed_integer_programs": len(cache),
        "largest_primal_gap": max(z["lp_gap"] for z in rows),
        "without_constant_even_if_all_quotes_relaxed": sum(not r["entry_possible"] for r in crossings),
        "examples": examples,
        "reference_grid": ref,
        "summary": counts,
        "original_equations_changed": False,
        "official_futures_verified": False,
        "sufficient_for_equilibrium": False,
        "identifies_proprietary_stocks": False,
        "interpretation": "The price screen changes upper bounds on the very same stocks used in consecutive quantity equations. A threshold is the first relaxation at which a constant fraction is no longer excluded, not an error estimate.",
    }
    return finish(
        target,
        r,
        {"期末双合约配对.csv": quotes_used, "价格与耗用范围.csv": rows, "可行阈值.csv": crossings},
    )


def verify():
    r = read(audit("joint_market"))
    check_hashes(r, FILES)
    require(r["spec"] == PLAN and r["families"] == 144 and len(r["examples"]) == 6, "Family")
    require(r["largest_primal_gap"] < mat.TOL and r["independent_programs"] >= 4 * 36, "Independent LP")
    for v in r["calendar"].values():
        require(sum(v.values()) == 26, "Pair ledger")
    for m in PLAN["dates"]:
        counts = [z for z in r["summary"] if z["mode"] == m]
        require(
            [z["bp"] for z in counts] == PLAN["error_bp"] and all(z["cases"] == 72 for z in counts), "Grid"
        )
        for k in ["full", "constant", "variable", "constant_allow_one_exception"]:
            a = [z[k] for z in counts]
            require(a == sorted(a), "Set inclusion")
    for z in r["examples"]:
        require(
            z["no_price_lower"] <= z["strict_lower"] and z["no_price_upper"] >= z["strict_upper"], "Screen"
        )
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--home", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    require(bool(args.home) == bool(args.out), "Provide both paths")
    result = compute(args.home, args.out) if args.home else verify()
    print(
        json.dumps(
            {k: result[k] for k in ("calendar", "families", "independent_programs", "largest_primal_gap")}
        )
    )
