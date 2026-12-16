"""Test national origin bounds when reported total stock is only a lower coverage bound."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from . import feed, origin, technology
from .record import (
    HERE,
    audit,
    check_hashes,
    close,
    fingerprints,
    finish,
    intake,
    mapped,
    private_directory,
    read,
    require,
)

SPEC = HERE / "stock_cover_scope.json"
PLAN = read(SPEC)
TOL = PLAN["tolerance"]
FILES = [*technology.FILES, HERE / "technology.py", audit("technology"), SPEC, Path(__file__).resolve()]


def share(m, k, fixed, upper):
    """Linear fractional program. Every stock, flow and bound is rescaled."""
    require(k >= 1 and m.exports == "free" and m.opening is None, "Opening composition and exports free")
    n = m.n
    t = np.arange(n)
    base = np.arange(n + 1)
    foreign = base + n + 1
    reexp = 2 * n + 2 + t
    d = reexp + n
    f = d + n
    width = 5 * n + 3
    B = np.zeros((3 * n + 2, width))
    E = np.zeros((2 * n + 1, width))
    E[t, t] = -1
    E[t, t + 1] = 1
    E[t, d] = 1
    E[t, reexp] = -1
    E[t, -1] = -(m.q - m.x)
    E[t + n, n + 1 + t] = -1
    E[t + n, n + 2 + t] = 1
    E[t + n, f] = 1
    E[t + n, reexp] = 1
    E[t + n, -1] = -m.m
    E[-1, d] = 1
    E[-1, f] = 1
    ub = m.s * k
    if fixed:
        ub[0] = m.s[0]
    require(
        m.s.min() > 0 and (m.q + m.m - m.x).sum() + m.s[0] - ub[-1] > 0,
        "Positive denominator for entire box",
    )
    B[base, base] = B[base, foreign] = -1
    B[base, -1] = m.s
    B[foreign, base] = B[foreign, foreign] = 1
    B[foreign, -1] = -ub
    B[reexp, reexp] = 1
    B[reexp, -1] = -m.x
    c = np.zeros(width)
    c[f] = -1 if upper else 1
    ans = origin.lp(
        c, B, np.zeros(len(B)), E, np.r_[np.zeros(2 * n), 1.0], np.zeros(width), np.full(width, np.inf)
    )
    require(ans is not None, "Survey containment")
    y, err = ans
    require(y[-1] > 0, "Scale")
    a = y / y[-1]
    total = a[base] + a[foreign]
    denom = (m.q + m.m - m.x).sum() + total[0] - total[-1]
    value = float(a[f].sum() / denom)
    err = max(
        err,
        abs(value - y[f].sum()),
        abs(denom - 1 / y[-1]),
        max(abs(a[f] - (m.m - a[reexp] - np.diff(a[foreign])))),
        max(abs(a[d] - (m.q - m.x + a[reexp] - np.diff(a[base])))),
        max(total - ub),
        max(m.s - total),
        max(a[reexp] - m.x),
    )
    require(err < TOL, "Unscaled budgets")
    bound = (m.m.sum() + ub[0] if upper else (m.m - m.x).sum() - ub[-1]) / (
        (m.q + m.m - m.x).sum() + ub[0] - ub[-1]
    )
    bound = max(0.0, min(1.0, float(bound)))
    gap = bound - value if upper else value - bound
    require(gap >= -TOL and -TOL <= value <= 1 + TOL, "Aggregate restriction")
    return (
        value,
        bound,
        float(gap),
        float(err),
        {
            "domestic_stock": a[base],
            "foreign_stock": a[foreign],
            "foreign_exports": a[reexp],
            "domestic_disappearance": a[d],
            "foreign_disappearance": a[f],
        },
    )


def backward(m, need, fixed):
    """Minimum feasible total ledger with zero foreign-origin disappearance."""
    require(len(need) == m.n and min(need) >= 0 and min(m.s) > 0, "Physical load")
    inflow = m.m - m.x
    z = np.r_[0.0, inflow.cumsum()]
    total = np.maximum(m.s, z)
    for i in range(m.n - 1, -1, -1):
        total[i] = max(total[i], total[i + 1] + need[i] - m.q[i] - inflow[i])
    domestic = total - z
    require(
        np.min(domestic) > -TOL and np.min(m.q - np.diff(domestic) - need) > -TOL, "Constructed stock path"
    )
    return (None if fixed and total[0] > m.s[0] + TOL else float(max(total / m.s))), total


def minimum_lp(m, need, fixed):
    """Independent level LP with both source balances and free export allocation."""
    n = m.n
    t = np.arange(n)
    a = np.arange(n + 1)
    f = a + n + 1
    e = t + 2 * n + 2
    width = 3 * n + 3
    B = np.zeros((3 * n + 2, width))
    b = np.r_[-m.s, np.zeros(n + 1), m.q - m.x - need]
    E = np.zeros((n, width))
    E[t, f[:-1]] = -1
    E[t, f[1:]] = 1
    E[t, e] = 1
    B[a, a] = B[a, f] = -1
    B[f, a] = B[f, f] = 1
    B[f, -1] = -m.s
    if fixed:
        B[f[0], -1] = 0.0
        b[f[0]] = m.s[0]
    B[e, t] = -1
    B[e, t + 1] = 1
    B[e, e] = -1
    ub = np.full(width, np.inf)
    ub[e] = m.x
    c = np.zeros(width)
    c[-1] = 1
    r = origin.lp(c, B, b, E, m.m, np.zeros(width), ub)
    if r is None:
        return None, None
    return float(r[0][-1]), r[1]


def weekly(home):
    stock = mapped(intake(home, "lc_inventory.csv"), "date")
    days = mapped(intake(home, "inventory_days.csv"), "date")
    s = set(stock) & set(days)
    result = []
    pairs = [
        ("stock_t", "total_days"),
        ("smelter_t", "up_days"),
        ("downstream_t", "down_days"),
        ("other_t", "other_days"),
    ]
    for d in sorted(s):
        lower = []
        upper = []
        for quantity, duration in pairs:
            a, b = float(stock[d][quantity]), float(days[d][duration])
            require(
                a > 0.5 and b > 0.05 and abs(round(a) - a) < TOL and abs(round(10 * b) - 10 * b) < TOL,
                "Display units",
            )
            lower.append((a - 0.5) / (b + 0.05))
            upper.append((a + 0.5) / (b - 0.05))
        result.append(
            {"date": d, "compatible": max(lower) <= min(upper), "lower": max(lower), "upper": min(upper)}
        )
    summary = {
        "tonnage_dates": len(stock),
        "days_dates": len(days),
        "both": len(s),
        "only_tonnes": len(stock) - len(s),
        "only_days": len(days) - len(s),
        "compatible": sum(r["compatible"] for r in result),
        "not_compatible": sum(not r["compatible"] for r in result),
        "used_in_model": False,
    }
    return summary, result


def run(m, meta, z, options):
    results = []
    zero = []
    history = []
    for fixed in (False, True):
        for k in PLAN["multipliers"]:
            current = {**meta, "opening_fixed": fixed, "multiple": k}
            record = {**current}
            for upper, tag in [(False, "lower"), (True, "upper")]:
                v, b, delta, err, w = share(m, k, fixed, upper)
                record.update(
                    {tag: v, tag + "_endpoint_bound": b, tag + "_attainment_gap": delta, tag + "_gap": err}
                )
                for j in range(m.n):
                    history.append(
                        {
                            **current,
                            "side": tag,
                            "month": feed.mat.REF[j + 1],
                            **{
                                key: float(vec[j + int(key.endswith("stock"))] * m.scale)
                                for key, vec in w.items()
                            },
                            "opening_domestic": float(w["domestic_stock"][j] * m.scale),
                            "opening_foreign": float(w["foreign_stock"][j] * m.scale),
                        }
                    )
            results.append(record)
        for label, amount in [
            ("unrestricted", np.zeros(m.n)),
            *((k, z @ v / m.scale) for k, v in options.items()),
        ]:
            mult, path = backward(m, amount, fixed)
            opt, err = minimum_lp(m, amount, fixed)
            require((mult is None) == (opt is None), "Initial feasibility")
            if mult is not None:
                close(opt, mult, TOL)
                err = max(err, abs(opt - mult))
            when = int(np.argmax(path / m.s))
            zero.append(
                {
                    **meta,
                    "opening_fixed": fixed,
                    "products": label,
                    "multiplier": mult,
                    "min_initial_multiple": float(path[0] / m.s[0]),
                    "limiting_month": feed.mat.REF[when],
                    "error": err,
                }
            )
    return results, zero, history


def span(values, field):
    data = [r[field] for r in values if r[field] is not None]
    return [min(data), max(data)] if data else None


def compute(home, out):
    technology.verify()
    ratios = technology.factors()
    ref = read(audit("origin"))["national"]
    cases = []
    floor = []
    paths = []
    for meta, inputs, goods in origin.input_records(home):
        shares, base, witnesses = run(origin.Origin(*inputs), meta, technology.matrix(goods), ratios)
        cases.extend(shares)
        floor.extend(base)
        paths.extend(witnesses)
    table = []
    zeros = []
    for win, fixed in product(feed.PLAN["periods"], (False, True)):
        for k in PLAN["multipliers"]:
            v = feed.subset(cases, window=win, opening_fixed=fixed, multiple=k)
            require(len(v) == 4, "Full sample")
            result = {
                "window": win,
                "opening_fixed": fixed,
                "multiple": k,
                "lower": span(v, "lower"),
                "upper": span(v, "upper"),
                "worst_lower_gap": max(q["lower_attainment_gap"] for q in v),
                "worst_upper_gap": max(q["upper_attainment_gap"] for q in v),
            }
            if k == 1:
                [national] = feed.subset(ref, window=win)
                for tag in ("lower", "upper"):
                    require(
                        max(abs(np.array(national[tag]) - result[tag])) < TOL,
                        "Restore measured-stock values",
                    )
            table.append(result)
        for tag in ["unrestricted", *ratios]:
            v = feed.subset(floor, window=win, opening_fixed=fixed, products=tag)
            require(len(v) == 4, "Level count")
            zeros.append(
                {
                    "window": win,
                    "opening_fixed": fixed,
                    "products": tag,
                    "multiple": span(v, "multiplier"),
                    "opening_min": span(v, "min_initial_multiple"),
                    "feasible": sum(z["multiplier"] is not None for z in v),
                    "binding": sorted({z["limiting_month"] for z in v if z["multiplier"] is not None}),
                }
            )
    day_info, dates = weekly(home)
    r = {
        "sha256_lf": fingerprints(FILES),
        "scope": PLAN,
        "shares": table,
        "zeros": zeros,
        "LPs": 2 * len(cases) + len(floor),
        "ratio_cases": len(cases),
        "stock_cases": len(floor),
        "gap": max(
            max(max(v["lower_gap"], v["upper_gap"]) for v in cases),
            max(v["error"] for v in floor if v["error"] is not None),
        ),
        "weekly_denominator": day_info,
        "estimates_coverage": False,
        "estimated_trade_shock": False,
        "scope_note": "These are conditional bounds for physical disappearance, not estimated foreign-use proportions or source shares of any individual buyer. A multiplier is a reporting stress, not an estimate of actual coverage. Stock days are not used to infer consumption.",
    }
    check(r)
    return finish(
        private_directory(out),
        r,
        {
            "hypotheses.csv": cases,
            "stock_minimum.csv": floor,
            "ledger_witness.csv": paths,
            "survey_date_check.csv": dates,
        },
    )


def check(r):
    check_hashes(r, FILES)
    require(
        r["scope"] == PLAN
        and r["ratio_cases"] == 192
        and r["stock_cases"] == 128
        and r["LPs"] == 512
        and r["gap"] < TOL
        and len(r["shares"]) == 48
        and len(r["zeros"]) == 32,
        "Coverage",
    )
    for win, fixed in product(feed.PLAN["periods"], (False, True)):
        v = feed.subset(r["shares"], window=win, opening_fixed=fixed)
        require([d["multiple"] for d in v] == PLAN["multipliers"], "Design")
        [z] = feed.subset(r["zeros"], window=win, opening_fixed=fixed, products="unrestricted")
        require(z["feasible"] == 4, "Unrestricted use")
        for i in [0, 1]:
            require(
                min(np.diff([-q["lower"][i] for q in v])) >= -TOL
                and min(np.diff([q["upper"][i] for q in v])) >= -TOL,
                "Wider bounds",
            )
            for elem in v:
                require(-TOL <= elem["lower"][i] <= elem["upper"][i] + TOL <= 1 + 2 * TOL, "Ranges")
                require(
                    (elem["lower"][i] <= TOL) == (elem["multiple"] >= z["multiple"][i] - TOL), "Zero test"
                )
    a = r["weekly_denominator"]
    require(
        a["compatible"] + a["not_compatible"] == a["both"]
        and a["both"] + a["only_days"] == a["days_dates"]
        and a["both"] + a["only_tonnes"] == a["tonnage_dates"]
        and not a["used_in_model"],
        "Survey dates",
    )


def verify():
    r = read(audit("stock_cover"))
    check(r)
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--home", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    require(bool(args.home) == bool(args.out), "Both paths")
    report = compute(args.home, args.out) if args.home else verify()
    print(json.dumps({k: report[k] for k in ("LPs", "gap", "weekly_denominator")}))
