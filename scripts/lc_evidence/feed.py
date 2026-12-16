"""Carbonate requirements from observed cathode output and an input-to-completion network."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import joint_market as jm
from . import usage
from .record import (
    HERE,
    audit,
    check_hashes,
    close,
    fingerprints,
    finish,
    intake,
    private_directory,
    read,
    require,
)

mat = jm.mat
SPEC = HERE / "feed_scope.json"
PLAN = read(SPEC)
TOL = PLAN["roundoff"]
FILES = list(
    dict.fromkeys(
        [
            *jm.FILES,
            *usage.FILES,
            HERE / "joint_market.py",
            audit("joint_market"),
            audit("usage"),
            SPEC,
            Path(__file__).resolve(),
        ]
    )
)
MODES = ("closed", "physical", "profile", "free")


def defined(q, n, u, d, h):
    require(
        len(q) == len(n) == len(d) == len(u) - 1 and 0 <= h < len(q) and isinstance(h, int), "Dimensions"
    )
    for v in (q, n, u, d):
        require(np.all(np.isfinite(v)) and np.min(v) >= 0, "Nonnegative quantities")
    require(min(d) > 0 and min(n) > 0, "Strictly positive basket and trade in this sample")


class Network:
    """Necessary and sufficient physical restrictions. Times are edges of months."""

    def __init__(self, q, n, u, h):
        self.q, self.n, self.u, self.h = q, n, u, h
        t = len(q)
        defined(q, n, u, np.ones(t), h)
        self.i, self.j = np.triu_indices(t + 1, h + 1)
        self.amount = u[self.i] + self.flows(q)
        self.imports = self.flows(n)
        self.by_j = [np.flatnonzero(self.j == b) for b in range(t + 1)]

    def flows(self, v, lead=0):
        values = np.r_[0.0, np.cumsum(v)]
        return values[self.j] - values[self.i + lead]

    def requirements(self, d):
        return self.flows(d, self.h)

    def dates(self, k):
        return int(self.i[k]), int(self.j[k])

    def relief(self, x):
        # Smallest cumulative external flow. Check all interval cuts on output.
        cumulative = np.zeros(len(self.q) + 1)
        for j, idx in enumerate(self.by_j[1:], 1):
            cumulative[j] = cumulative[j - 1]
            if idx.size:
                cumulative[j] = max(cumulative[j], float(np.max(cumulative[self.i[idx]] + x[idx])))
        deliveries = np.diff(cumulative)
        require(
            min(deliveries) >= 0 and np.min(self.flows(deliveries) - x) >= -TOL * max(self.q),
            "Dated relief",
        )
        return deliveries

    def limits(self, d):
        defined(self.q, self.n, self.u, d, self.h)
        r = self.requirements(d)
        no = self.amount / r
        yes = (self.amount + self.imports) / r
        need = (r - self.amount) / self.imports
        k0 = int(np.argmin(no))
        k1 = int(np.argmin(yes))
        kn = int(np.argmax(need))
        e = self.relief(r - self.amount)
        return {
            "closed": float(no[k0]),
            "physical": float(yes[k1]),
            "profile": float(max(0, need[kn])),
            "free": float(e.sum() / d[self.h :].sum()),
            "tight_closed": self.dates(k0),
            "tight_physical": self.dates(k1),
            "tight_profile": self.dates(kn) if need[kn] > 0 else None,
        }

    def upper(self, base, other, physical):
        # A negative frontier means even the base products fail.
        r = self.requirements(base)
        x = self.requirements(other)
        require(np.min(x) > 0, "Positive marginal material")
        v = (self.amount + int(physical) * self.imports - r) / x
        k = int(np.argmin(v))
        return float(v[k]), self.dates(k)


def direct(q, n, u, d, h, kind, base=None):
    """Independent primal verification using allocations by use date and completion month."""
    defined(q, n, u, d, h)
    require(kind in MODES, "Program")
    size = len(q)
    edge = [(s, t) for t in range(h, size) for s in range(t - h, t + 1)]
    # Variables are carried stock I0..IT, actual dated deliveries to completions
    # and either a common scalar or the additional external flow at each date.
    start = size + 1
    tail = start + len(edge)
    extra = size if kind == "free" else 1
    width = tail + extra
    source = np.zeros((size, width))
    demand = np.zeros((size - h, width))
    scale = float(np.mean(q))
    cols = np.arange(size)
    source[cols, cols] = -1
    source[cols, cols + 1] = 1
    for k, (s, t) in enumerate(edge, start):
        source[s, k] = 1
        demand[t - h, k] = -1
    rhs = q / scale
    target = np.zeros(size - h)
    obj = np.zeros(width)
    if kind in ("closed", "physical"):
        if kind == "physical":
            rhs = rhs + n / scale
        obj[tail] = -1
        demand[:, tail] = d[h:] / scale
        if base is not None:
            target = -base[h:] / scale
    else:
        require(base is None, "Do not add baseline to relief")
        target = -d[h:] / scale
        if kind == "profile":
            source[:, tail] = -n / scale
            obj[tail] = 1
        else:
            source[cols, tail + cols] = -1
            obj[tail:] = scale / d[h:].sum()
    bounds = [(0, v / scale) for v in u] + [(0, None)] * (len(edge) + extra)
    res = linprog(
        obj,
        A_ub=source,
        b_ub=rhs,
        A_eq=demand,
        b_eq=target,
        bounds=bounds,
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if base is not None and res.status == 2:
        return None
    require(
        res.success
        and min(res.x) >= -TOL
        and np.max(source @ res.x - rhs) < TOL
        and max(abs(demand @ res.x - target)) < TOL
        and max(res.x[:start] - u / scale) < TOL,
        "Primal witness",
    )
    sign = -1 if kind in ("closed", "physical") else 1
    return sign * float(res.fun)


def check_programs(net, d, results, cache):
    key = tuple(v.tobytes() for v in (net.q, net.n, net.u, d)) + (net.h,)
    if key not in cache:
        args = (net.q, net.n, net.u, d, net.h)
        vals = {k: direct(*args, k) for k in MODES}
        cache[key] = vals
    gap = max(abs(results[k] - cache[key][k]) for k in MODES)
    require(
        gap < TOL
        and (results["closed"] >= 1 - TOL) == (results["profile"] <= TOL)
        and (results["physical"] >= 1 - TOL) == (results["profile"] <= 1 + TOL),
        "Witness and cuts",
    )
    return gap


def confirm_upper(net, base, add, physical, cache):
    key = tuple(v.tobytes() for v in (net.q, net.n, net.u, base, add)) + (net.h, physical)
    mode = "physical" if physical else "closed"
    if key not in cache:
        cache[key] = direct(net.q, net.n, net.u, add, net.h, mode, base)
    val, dates = net.upper(base, add, physical)
    witness = cache[key]
    require(
        (witness is None and val < -TOL) or (witness is not None and abs(val - witness) < TOL),
        "Product route frontier",
    )
    return val, dates, abs(val - witness) if witness is not None else 0.0


def products(home, ledger):
    raw = intake(home, "cathodes.csv")
    table = {r["date"][:7]: r for r in raw}
    require(len(table) == len(raw) == 69, "Original production table")
    out = []
    for v in ledger[1:]:
        row = table[v["month"]]
        close(float(row["lc_output_t"]), v["book"])
        r = {
            k: float(row[k + "_t"])
            for k in ("lfp", "lmo", "lco", "ncm333", "ncm523", "ncm622", "ncm811", "ncm_reported")
        }
        require(min(r.values()) > 0, "Product support")
        rest = r["ncm_reported"] - sum(r["ncm" + k] for k in ("333", "523", "622", "811"))
        close(rest, float(row["ncm_reported_minus_four_t"]))
        require(rest >= 0, "Overlapping grades")
        out.append({"month": v["month"], **r, "unallocated": rest})
    return out


def basket(cathodes, intensity):
    require(intensity in PLAN["intensity"], "Product intensity")
    parameters = usage.ranges(usage.firm_rows()[0])
    rate = {k: a[PLAN["intensity"].index(intensity)] for k, a in parameters.items()}

    def values(name):
        return np.asarray([r[name] for r in cathodes], float)

    low = sum(rate[k] * values(k.lower()) for k in ("LFP", "LMO", "LCO"))
    regular = rate["ordinary"] * (values("ncm333") + values("ncm523"))
    six = rate["ordinary"] * values("ncm622")
    return low, regular, six


def inventories(ledger, prices, snapshot):
    def v(k):
        return np.asarray([r[snapshot + "_" + k + "_t"] for r in ledger], float)

    cap = {"total": v("stock"), "smelter": v("smelter")}
    for item, u in cap.items():
        yield item, "none", None, u
    yield "zero", "none", None, np.zeros(len(ledger))
    if snapshot == "previous":
        for mode in ("survey", "end"):
            b = np.zeros(len(ledger))
            for j, r in enumerate(ledger):
                p = prices[mode].get(r["month"])
                if p and p["Fmax"] is not None:
                    b[j] = jm.cut(p["P"], p["Fmax"], 1.0, 1.0)
            for bp, (item, u) in product(PLAN["quote_error_bp"], cap.items()):
                yield item, mode, bp, np.where(b > bp, 0.0, u)


def dates(ledger, ij):
    if ij is None:
        return ""
    i, j = ij
    return ledger[i + 1]["month"] + ".." + ledger[j]["month"]


def full_grid(home):
    materials = mat.ledger(home)
    prices = jm.quotes(home, materials)
    cathodes = products(home, materials)
    inventory = []
    actual = []
    witness = {}
    fractions = {}
    table = []
    surface = []
    require(
        PLAN["periods"] == mat.PLAN["windows"]
        and PLAN["initial"] == mat.REF[0]
        and PLAN["first"] == mat.REF[1],
        "Stable dates",
    )
    for window, production, snapshot in product(PLAN["periods"], PLAN["production"], PLAN["vintages"]):
        size = mat.REF.index(PLAN["periods"][window])
        group = materials[: size + 1]
        inflow = "world" if window == "un_overlap" else "net"
        q0 = np.array([r[production] for r in group[1:]], float)
        n = np.array([r[inflow] for r in group[1:]], float)
        S = np.array([r[snapshot + "_stock_t"] for r in group])
        base = q0 - np.diff(S)
        apparent = base + n
        require(min(base) > 0, "Lossless availability")
        meta = {"window": window, "production": production, "snapshot": snapshot}
        for i, v in enumerate(group[1:]):
            inventory.append(
                {
                    **meta,
                    "month": v["month"],
                    "Q": q0[i],
                    "N": n[i],
                    "change": S[i + 1] - S[i],
                    "domestic_if_reported_stock_fixed": base[i],
                    "apparent": apparent[i],
                }
            )
        for unit in PLAN["intensity"]:
            b, l, m = basket(cathodes[:size], unit)
            for i, r in enumerate(cathodes[:size]):
                if production == "book" and snapshot == "previous" and window == "plus_rounded":
                    actual.append(
                        {
                            "month": r["month"],
                            "intensity": unit,
                            "three": b[i],
                            "ordinary_increment": l[i],
                            "six_increment": m[i],
                            "unallocated_output": r["unallocated"],
                            "excluded_811": r["ncm811"],
                        }
                    )
            variants = list(inventories(group, prices, snapshot)) + [
                ("fixed_survey", "none", None, np.zeros(size + 1))
            ]
            for (name, quote, bp, u), h in product(variants, PLAN["leads"]):
                q = base if name == "fixed_survey" else q0
                net = Network(q, n, u, h)
                design = {**meta, "intensity": unit, "cap": name, "quote": quote, "bp": bp, "lead": h}
                for route, d in [("three", b), ("ordinary", b + l), ("with_six", b + l + m)]:
                    result = net.limits(d)
                    gap = check_programs(net, d, result, witness)
                    table.append(
                        {
                            **design,
                            "route": route,
                            "months": size,
                            "tested_completions": size - h,
                            "relative_to_output": float(d.sum() / q0.sum()),
                            "relative_to_apparent": float(d.sum() / apparent.sum()),
                            "above_apparent_same_month": int(sum(d > apparent)),
                            **{
                                k: (dates(group, v) if k.startswith("tight_") else v)
                                for k, v in result.items()
                            },
                            "closed_pass": result["closed"] >= 1 - TOL,
                            "physical_pass": result["physical"] >= 1 - TOL,
                            "lp_gap": gap,
                        }
                    )
                for full in (False, True):
                    for tag, main, part in [("low_grades", b, l), ("six_given_low", b + l, m)]:
                        val, at, gap = confirm_upper(net, main, part, full, fractions)
                        surface.append(
                            {
                                **design,
                                "extra": tag,
                                "trade_available": full,
                                "feasible_at_zero": val >= -TOL,
                                "raw_limit": val,
                                "share": max(0.0, min(val, 1.0)) if val >= -TOL else None,
                                "interval": dates(group, at),
                                "lp_gap": gap,
                            }
                        )
    return table, surface, inventory, actual, len(witness) * len(MODES), len(fractions), cathodes


def subset(rows, **kwargs):
    return [v for v in rows if all(v[k] == x for k, x in kwargs.items())]


def compact(table):
    result = []
    for window in PLAN["periods"]:
        for name in ("three", "ordinary", "with_six"):
            for h in PLAN["leads"]:
                rows = subset(table, window=window, lead=h, route=name, quote="none", cap="fixed_survey")
                require(len(rows) == 8, "Complete snapshot/quantity/intensity set")
                result.append(
                    {
                        "window": window,
                        "lead": h,
                        "route": name,
                        **{
                            k: [min(r[k] for r in rows), max(r[k] for r in rows)]
                            for k in (
                                "relative_to_output",
                                "relative_to_apparent",
                                "above_apparent_same_month",
                                "closed",
                                "physical",
                            )
                        },
                        "closed_pass": sum(v["closed_pass"] for v in rows),
                        "physical_pass": sum(v["physical_pass"] for v in rows),
                    }
                )
    return result


def selected(table, frontiers):
    w, p, s, name = PLAN["main"]
    v = subset(table, window=w, production=p, snapshot=s, route=name)
    f = subset(frontiers, window=w, production=p, snapshot=s)
    cases = []
    for row in v:
        if row["quote"] != "none" and not (row["bp"] == 0 and row["cap"] == "total"):
            continue
        look = {k: row[k] for k in ("intensity", "lead", "cap", "quote", "bp")}
        cond = subset(f, **look, trade_available=False)
        require(len(cond) == 2, "Route witnesses")
        cases.append(
            {
                **look,
                **{k: row[k] for k in ["closed", "physical", "profile", "free", "tight_closed"]},
                **{r["extra"]: r["share"] for r in cond},
            }
        )
    return cases


def compute(home, out):
    usage.build()
    jm.verify()
    table, frontiers, inventory, actual, main_lp, inversion_lp, fields = full_grid(home)
    pub = selected(table, frontiers)
    summary = compact(table)
    counts = []
    for cap in ["zero", "smelter", "total", "fixed_survey"]:
        for h in PLAN["leads"]:
            r = subset(table, cap=cap, window="book", quote="none", lead=h, route="ordinary")
            counts.append(
                {
                    "cap": cap,
                    "lead": h,
                    "rows": len(r),
                    "closed_pass": sum(z["closed_pass"] for z in r),
                    "physical_pass": sum(z["physical_pass"] for z in r),
                    **{k: [min(z[k] for z in r), max(z[k] for z in r)] for k in MODES},
                }
            )
    quote_cases = []
    for quote, bp, h in product(["end", "survey"], PLAN["quote_error_bp"], PLAN["leads"]):
        z = subset(table, window="book", route="ordinary", cap="total", quote=quote, lead=h, bp=bp)
        require(len(z) == 4, "All quote cases")
        quote_cases.append(
            {
                "quote": quote,
                "bp": bp,
                "lead": h,
                "n": len(z),
                "closed_pass": sum(v["closed_pass"] for v in z),
                "physical_pass": sum(v["physical_pass"] for v in z),
                "closed": [min(v["closed"] for v in z), max(v["closed"] for v in z)],
            }
        )
    report = {
        "sha256_lf": fingerprints(FILES),
        "scope": PLAN,
        "grid": len(table),
        "frontiers": len(frontiers),
        "primal_LPs": main_lp,
        "route_LPs": inversion_lp,
        "lp_gap": max(v["lp_gap"] for v in [*table, *frontiers]),
        "unassigned_positive_months": sum(v["unallocated"] > 0 for v in fields),
        "fixed_survey": summary,
        "main": pub,
        "book_counts": counts,
        "price_checks": quote_cases,
        "independent_identity": "Physical requirements depend on product outputs and issuer quantities. No Q, trade, inventory, basis or price enters demand. A common data provider is possible. The output proxy is not a fitted shock or the full household demand.",
        "closure_changed": False,
        "identification": False,
        "trade_in_model": False,
        "true_monthly_demand": False,
        "interpretation": "Compatibility of material delivery under conditional route, timing and title assumptions. A zero pass count is a failure of that mapping. Passing cannot establish an economic equilibrium. Unconstrained other uses, initial WIP and lossless storage favor coverage.",
    }
    review(report)
    return finish(
        private_directory(out),
        report,
        {
            "grid.csv": table,
            "frontiers.csv": frontiers,
            "stock_trade.csv": inventory,
            "requirements.csv": actual,
            "selected.csv": pub,
            "comparison.csv": counts,
        },
    )


def review(r):
    check_hashes(r, FILES)
    require(
        r["scope"] == PLAN
        and r["grid"] == 4 * 2 * (16 + 4) * 2 * 3 * 3
        and r["frontiers"] * 3 == r["grid"] * 4,
        "Coverage",
    )
    require(
        len(r["book_counts"]) == 12
        and len(r["fixed_survey"]) == 36
        and len(r["price_checks"]) == 18
        and len(r["main"]) == 36
        and r["lp_gap"] < TOL,
        "Evidence",
    )
    for row in r["main"]:
        require(
            0 < row["closed"] < row["physical"]
            and (row["profile"] <= TOL) == (row["closed"] >= 1 - TOL)
            and (row["free"] <= TOL) == (row["closed"] >= 1 - TOL),
            "Relief",
        )
        if row["lead"] < 2:
            compare = {k: row[k] for k in ("cap", "quote", "intensity")}
            [following] = subset(r["main"], **compare, lead=row["lead"] + 1)
            require(
                row["closed"] <= following["closed"] + TOL
                and row["physical"] <= following["physical"] + TOL,
                "Lead nesting",
            )
    for case in r["book_counts"]:
        require(
            case["rows"] == 8 and 0 <= case["closed_pass"] <= case["physical_pass"] <= 8, "Snapshot groups"
        )
    require(
        not any(
            r[k] for k in ["identification", "true_monthly_demand", "closure_changed", "trade_in_model"]
        ),
        "Scope",
    )


def verify():
    r = read(audit("feed"))
    review(r)
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--home", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    require(bool(args.home) == bool(args.out), "Both paths")
    report = compute(args.home, args.out) if args.home else verify()
    print(json.dumps({k: report[k] for k in ("grid", "frontiers", "primal_LPs", "route_LPs", "lp_gap")}))
