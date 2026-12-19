"""Test E25 with cathode inputs and a common inventory measurement rule."""

from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from model.dsge.parameters import Parameters
from . import feed
from .record import HERE, audit, check_hashes, close, read, require, rows

SPEC = HERE / "material_test_scope.json"
PLAN = read(SPEC)
FILES = [*feed.FILES, audit("feed"), SPEC, Path(__file__).resolve()]
TOL = PLAN["tol"]


def first_shortage(q, s, d, a, h, lo=0.0, hi=1.0):
    """Exact reachability check in tonnes for a fixed band on inventory shares.

    Incoming resources are largest at the upper opening stock. At each
    completion fill early work first out of resources above the lower stock.
    One tonne of this work delivers one tonne next month, while stock delivers
    a <= 1. Both can replace unmeasured use, which has no upper bound.
    """
    stock = hi * s[0]
    pending = d.astype(float, copy=True)
    pending[:h] = 0.0  # Most favorable pre-window WIP.
    for i, demand in enumerate(pending):
        supply = a * stock + q[i] - demand
        floor = lo * s[i + 1]
        if supply < floor - TOL * max(s):
            return i
        # Earliest completion first: its deadline is tighter. A later
        # load already eligible now remains eligible next month.
        for j in range(i + 1, min(i + 1 + h, len(d))):
            early = min(pending[j], max(0.0, supply - floor))
            pending[j] -= early
            supply -= early
        stock = min(hi * s[i + 1], supply)
    return None


def solve(q, s, d, a, h, net=None):
    """Minimize stock-share range, or net-import multiplier at constant share."""
    m = len(q)
    require(m > 0 and len(s) == m + 1 and len(d) == m, "Monthly alignment")
    require(0 < a <= 1 and h in (0, 1, 2), "Survival and timing")
    for v in [q, s, d] + ([] if net is None else [net]):
        require(np.isfinite(v).all() and min(v) > 0, "Positive finite physical inputs")
    scale = float(max(s))
    # r[0..m] survey shares, y,z one- and two-month early fractions, lower and
    # upper shares, then lambda. Inventory at t is r[t] * s[t].
    t = np.arange(m)
    r = np.arange(m + 1)
    y = m + 1 + t
    z = y + m
    size = 3 * m + 4
    A = np.zeros((4 * m + 2, size))
    rhs = np.zeros(len(A))
    c = np.zeros(size)
    A[t, t] = -a * s[:-1] / scale
    A[t, t + 1] = s[1:] / scale
    A[t, y] = -d / scale
    A[t[:-1], y[1:]] = d[1:] / scale
    A[t, z] = -d / scale
    A[t[:-2], z[2:]] = d[2:] / scale
    A[3 * m + 2 + t, y] = A[3 * m + 2 + t, z] = 1
    rhs[3 * m + 2 + t] = 1
    rhs[t] = (q - d) / scale
    A[m + r, r], A[m + r, -3] = -1, 1
    A[2 * m + 1 + r, r], A[2 * m + 1 + r, -2] = 1, -1
    bounds = [(0, 1)] * (m + 1) + [(0, int(h >= 1))] * m + [(0, int(h == 2))] * m + [(0, 1)] * 2
    if net is None:
        c[-3:-1] = [-1, 1]
        bounds.append((0, 0))
    else:
        require(len(net) == m, "Trade alignment")
        A[t, -1] = -net / scale
        c[-1] = 1
        bounds.append((0, None))
        # Require the upper and lower share to agree.
        A = np.vstack((A, -np.eye(1, size, size - 3) + np.eye(1, size, size - 2)))
        rhs = np.r_[rhs, 0.0]
    fit = linprog(c, A_ub=A, b_ub=rhs, bounds=bounds, method="highs",
                  options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})
    if fit.status == 2 and net is None:
        when = first_shortage(q, s, d, a, h)
        require(when is not None, "Infeasible LP needs independent shortage")
        return {"failure": when}
    require(fit.success, str(fit.message))
    x = fit.x
    lower, upper = fit.lower.marginals, fit.upper.marginals
    dual = fit.ineqlin.marginals
    dual_value = dual @ rhs + upper @ np.array([b[1] or 0 for b in bounds])
    err = max(max(A @ x - rhs), max(dual), max(-lower), max(upper), max(-x),
              max(x[:-1] - [b[1] for b in bounds[:-1]]),
              float(abs(c @ x - dual_value)), max(abs(c - A.T @ dual - lower - upper)))
    require(err < TOL, "Primal, dual and objective check")
    sh, one, two = x[r], x[y] * d, x[z] * d
    stock = sh * s
    supply = q if net is None else q + x[-1] * net
    feed_t = d - one - two + np.r_[one[1:], 0.0] + np.r_[two[2:], 0.0, 0.0][:m]
    other = supply + a * stock[:-1] - stock[1:] - feed_t
    require(min(other) >= -TOL * scale and min(feed_t) >= -TOL * scale, "Use in tonnes")
    close(sum(feed_t) + one[0] + sum(two[:2]), sum(d), TOL * scale)
    close(np.ptp(sh), fit.fun if net is None else 0.0, TOL)
    lo, hi = float(min(sh)), float(max(sh))
    require(first_shortage(supply, s, d, a, h, lo, hi) is None, "Stock-band replay")
    return {"failure": None, "value": float(fit.fun), "err": float(err), "share": sh,
            "one": one, "two": two, "fed": feed_t, "unassigned": other}


def inputs(base):
    home = Path(base) / "第一阶段_产业依据与方程检验/研究复核"
    cert = read(audit("feed"))
    check_hashes(cert, feed.FILES)
    ledger = feed.mat.ledger(home)
    outputs = feed.products(home, ledger)
    prior = home / "实证准备_20261216/32_实物耗用与供给边界"
    recorded = rows(prior / "requirements.csv", cert["local_sha256"]["requirements.csv"])
    baskets = {}
    for intensity in PLAN["intensity"]:
        b, l, m = feed.basket(outputs, intensity)
        saved = [r for r in recorded if r["intensity"] == intensity]
        require([r["month"] for r in saved] == [r["month"] for r in outputs], "Completion calendar")
        for key, values in zip(("three", "ordinary_increment", "six_increment"), (b, l, m)):
            for r, v in zip(saved, values):
                close(float(r[key]), v)
        baskets[intensity] = {"three": b, "ordinary": b + l, "with_six": b + l + m}
    require(ledger[0]["month"] == PLAN["opening"] and ledger[1]["month"] == PLAN["first"], "Calendar")
    require(Parameters().inventory_survival == PLAN["survival"][1], "Synthetic survival")
    end = feed.mat.REF.index(PLAN["last"])
    return ledger[:end + 1], baskets

def common_interval(q, s, d, a, h, witness):
    """Common-share projection is convex. Locate its endpoints from inside."""
    def endpoint(target):
        if first_shortage(q, s, d, a, h, target, target) is None:
            return float(target)
        good, bad = witness, target
        for _ in range(36):
            mid = (good + bad) / 2
            if first_shortage(q, s, d, a, h, mid, mid) is None:
                good = mid
            else:
                bad = mid
        return float(good)

    require(first_shortage(q, s, d, a, h, witness, witness) is None, "Share witness")
    return endpoint(0), endpoint(1)


def summarize(table):
    factors = [r["net_multiplier"] for r in table]
    return {
        "pairs": len(table),
        "constant_closed": sum(r["closed"] == "constant" for r in table),
        "varying_only_closed": sum(r["closed"] == "varying" for r in table),
        "infeasible_closed": sum(r["closed"] == "infeasible" for r in table),
        "constant_with_trade": sum(r["trade"] == "constant" for r in table),
        "infeasible_with_trade": sum(r["trade"] == "infeasible" for r in table),
        "full_survey_closed": sum(r["closed_share_max"] == 1 for r in table),
        "full_survey_trade": sum(r["trade_share_max"] == 1 for r in table),
        "net_multiplier_range": [min(factors), max(factors)],
    }


def run(base):
    ledger, measures = inputs(base)
    n = len(ledger) - 1
    net = np.array([r["net"] for r in ledger[1:]])
    require(min(net) > 0 and PLAN["net"] == [0, 1], "Positive net profile")
    names = ["production", "survey", "stock", "basket", "intensity", "timing", "survival"]
    records, paths, checks, primary = [], [], [], []
    for key in product(*(PLAN[k] for k in names)):
        prod, survey, stock, basket, intensity, h, a = key
        record = dict(zip(names, key))
        record["pair"] = len(records) + 1
        q = np.array([r[prod] for r in ledger[1:]])
        s = np.array([r[survey + "_" + stock + "_t"] for r in ledger])
        d = measures[intensity][basket][:n]
        boundary = solve(q, s, d, a, h, net)
        threshold = record["net_multiplier"] = boundary["value"]
        cases = [("constant_limit", threshold, boundary)]
        for tag, g in zip(("closed", "trade"), PLAN["net"]):
            v = solve(q + g * net, s, d, a, h)
            when = v["failure"]
            fixed = when is None and v["value"] < TOL
            require(fixed == (threshold <= g + TOL), "Constant-share threshold replay")
            record[tag] = "infeasible" if when is not None else ("constant" if fixed else "varying")
            record[tag + "_range"] = None if when is not None else v["value"]
            record[tag + "_first_fail"] = None if when is None else ledger[when + 1]["month"]
            left, right = (None, None)
            if fixed:
                left, right = common_interval(q + g * net, s, d, a, h, v["share"][0])
            record[tag + "_share_min"] = left
            record[tag + "_share_max"] = right
            cases.append((tag, g, v))
        for tag, g, v in cases:
            if v["failure"] is None:
                checks.append(v["err"])
            for i, point in enumerate(ledger[1:]):
                status = "witness"
                if v["failure"] is not None:
                    status = ("prior" if i < v["failure"] else
                              "first_failure" if i == v["failure"] else "after_failure")
                item = {
                    "pair": record["pair"], "case": tag, "month": point["month"], "status": status,
                    "survey0": ledger[i][survey], "survey1": point[survey],
                    "q_t": q[i], "net_t": net[i], "net_multiplier": g, "net_used_t": g * net[i],
                    "survey_start_t": s[i], "survey_end_t": s[i + 1], "required_t": d[i],
                    "fraction0": None, "fraction1": None, "inventory0_t": None, "inventory1_t": None,
                    "lost_t": None, "one_early_t": None, "two_early_t": None, "current_feed_t": None, "unassigned_t": None,
                }
                if v["failure"] is None:
                    b, e = v["share"][i:i + 2]
                    item.update(fraction0=b, fraction1=e, inventory0_t=b * s[i],
                                inventory1_t=e * s[i + 1], lost_t=(1 - a) * b * s[i],
                                one_early_t=v["one"][i], two_early_t=v["two"][i], current_feed_t=v["fed"][i],
                                unassigned_t=v["unassigned"][i])
                paths.append(item)
        records.append(record)
        if key[:4] == ("book", "previous", "stock", "ordinary"):
            primary.append(record)
    summary = {
        "months": n, "start": ledger[1]["month"], "end": ledger[-1]["month"],
        "units": "tonnes; inventory ranges and net multipliers in fractions",
        "uses_apparent_demand_as_target": False, "observed_total_use": False,
        "new_equilibrium": False, "count_lp": 3 * len(records),
        "max_scaled_error": max(checks), "all": summarize(records), "primary": primary,
        "by_basket": {b: summarize([r for r in records if r["basket"] == b]) for b in PLAN["basket"]},
        "by_timing_five": {str(h): summarize([r for r in records if r["basket"] == "ordinary"
                                             and r["timing"] == h]) for h in PLAN["timing"]},
    }
    return summary, {"material_bounds.csv": records, "material_paths.csv": paths}
