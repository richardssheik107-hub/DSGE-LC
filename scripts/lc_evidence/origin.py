"""Sharp physical-origin shares, without assigning imported tonnes by assumption."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import feed
from .record import (
    HERE,
    audit,
    check_hashes,
    close,
    doc,
    fingerprints,
    finish,
    mapped,
    private_directory,
    read,
    require,
    rows,
)

SPEC = HERE / "origin_scope.json"
PLAN = read(SPEC)
TOL = PLAN["tolerance"]
FILES = [*feed.FILES, HERE / "feed.py", audit("feed"), SPEC, Path(__file__).resolve()]


def lp(c, B, b, E, e, lo, hi):
    """Return a checked primal optimum or an explicit infeasibility flag."""
    model = linprog(
        c,
        A_ub=B,
        b_ub=b,
        A_eq=E,
        b_eq=e,
        bounds=list(zip(lo, hi, strict=True)),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if model.status == 2:
        return None
    require(model.success, "LP status")
    x = model.x
    d = model.lower.marginals
    a = model.upper.marginals
    finite = np.isfinite(hi)
    require(
        max(-d) <= TOL and max(a) <= TOL and np.max(abs(a[~finite]), initial=0.0) <= TOL,
        "Bound multipliers",
    )
    dual = lo @ d + hi[finite] @ a[finite]
    error = max(0.0, max(lo - x), max(x - hi))
    gradient = c - a - d
    if E is not None:
        y = model.eqlin.marginals
        gradient -= E.T @ y
        dual += y @ e
        error = max(error, max(abs(E @ x - e)))
    if B is not None:
        y = model.ineqlin.marginals
        gradient -= B.T @ y
        dual += y @ b
        error = max(error, max(B @ x - b), max(y))
    error = max(error, abs(c @ x - dual), max(abs(gradient)))
    require(error < TOL, "Primal and dual certificates")
    return x, float(error)


class Origin:
    def __init__(self, q, m, x, s, opening=None, exports="free"):
        require(len(q) == len(m) == len(x) == len(s) - 1 and len(q) > 0, "Coverage")
        require(exports in PLAN["exports"] and (opening is None or 0 <= opening <= 1), "Allocation")
        self.n = len(q)
        self.scale = float(np.mean(q))
        require(
            self.scale > 0 and all(np.all(np.isfinite(a)) and min(a) >= 0 for a in (q, m, x, s)),
            "Quantities",
        )
        self.q, self.m, self.x, self.s = [np.asarray(r, dtype=float) / self.scale for r in (q, m, x, s)]
        self.opening = opening
        self.exports = exports
        self.a = self.q + self.m - self.x - np.diff(self.s)
        require(
            min(self.m - self.x) >= 0 and min(self.q - self.x) >= 0 and min(self.a) > 0, "Export resources"
        )

    def both(self, d, h, upper):
        # Full accounting LP: foreign stock, foreign exports, other uses by
        # foreign/domestic source, and two arrays of dated material allocations.
        n = self.n
        edges = [(i, j) for j in range(n) if d[j] > 0 for i in range(max(0, j - h), j + 1)]
        size = len(edges)
        offset = 4 * n + 1
        dim = offset + 2 * size
        E = np.zeros((3 * n, dim))
        b = np.r_[self.m, self.q - self.x - np.diff(self.s), d]
        lo = np.zeros(dim)
        hi = np.full(dim, np.inf)
        z = np.arange(n + 1)
        fx = np.arange(n + 1, 2 * n + 1)
        fo = fx + n
        do = fo + n
        hi[z] = self.s
        hi[fx] = self.x
        if self.opening is not None:
            hi[0] = lo[0] = self.opening * self.s[0]
        if self.exports == "foreign":
            lo[fx] = self.x
        if self.exports == "domestic":
            hi[fx] = 0
        t = np.arange(n)
        E[t, t] = -1
        E[t, t + 1] = 1
        E[t, fx] = 1
        E[n + t, :] = -E[t, :]
        E[t, fo] = 1
        E[n + t, do] = 1
        obj = np.zeros(dim)
        for k, (i, j) in enumerate(edges, offset):
            E[i, k] = E[n + i, k + size] = E[2 * n + j, k] = E[2 * n + j, k + size] = 1
            obj[k] = -1 if upper else 1
        ans = lp(obj, None, None, E, b, lo, hi)
        if ans is None:
            return None
        sol, err = ans
        foreign = np.zeros(n)
        domestic = np.zeros(n)
        for k, (i, _) in enumerate(edges, offset):
            foreign[i] += sol[k]
            domestic[i] += sol[k + size]
        f = self.m - sol[fx] - np.diff(sol[z])
        w = self.q - self.x + sol[fx] - np.diff(self.s - sol[z])
        err = float(
            max(
                err,
                max(abs(f - foreign - sol[fo])),
                max(abs(w - domestic - sol[do])),
                max(abs(f + w - self.a)),
            )
        )
        require(err < TOL, "Origin accounting")
        witness = {
            "import_stock": sol[z],
            "reexport": sol[fx],
            "foreign_used": f,
            "domestic_used": w,
            "assigned_foreign": foreign,
            "assigned_domestic": domestic,
        }
        return float(sum(foreign) / sum(d)), witness, err

    def one(self, d, h, upper):
        # Independent LP uses no second origin, export variable or dated pairs.
        # Stock can be retained, issued to named producers or used elsewhere.
        n = self.n
        supply = (self.m if upper else self.q).copy()
        if self.exports == ("foreign" if upper else "domestic"):
            supply -= self.x
        cap = self.s.copy()
        if self.opening is not None:
            cap[0] *= self.opening if upper else 1 - self.opening
        t = np.arange(n)
        use = n + 1 + t
        pref = use + n
        dim = 3 * n + 1
        B = np.zeros((4 * n, dim))
        hi = np.r_[cap, self.a, np.full(n, np.inf)]
        B[t, t] = -1
        B[t, t + 1] = 1
        B[t, pref] = 1
        B[n + t, pref] = 1
        B[n + t, use] = -1
        cum = np.tril(np.ones((n, n)))
        B[2 * n : 3 * n, use] = cum
        B[3 * n :, use] = -cum
        due = np.cumsum(d)
        b = np.r_[supply, np.zeros(n), due[np.minimum(t + h, n - 1)], -due]
        obj = np.zeros(dim)
        obj[pref] = -1
        result = lp(obj, B, b, None, None, np.zeros(dim), hi)
        if result is None:
            return None
        sol, err = result
        a, b = sol[use], sol[pref]
        current = cap[0]
        assigned = 0.0
        for j in range(n):
            old = current
            current = min(cap[j + 1], supply[j] + old - b[j])
            issued = supply[j] + old - current
            require(-TOL < current and b[j] - TOL <= issued <= self.a[j] + TOL, "Origin reconstruction")
            assigned += min(issued, a[j])
        close(assigned, sum(b), TOL)
        if not h:
            # With simultaneous delivery the maximum preferred share is
            # 1 minus minimum freely supplied tonnes from the other channel.
            test = feed.Network(supply, np.ones(n), cap, 0)
            delta = test.relief(test.requirements(d) - test.amount)
            err = max(err, abs((d.sum() - delta.sum()) - assigned))
            require(err < TOL, "Third check via interval deficits")
        share = assigned / d.sum()
        return float(share if upper else 1 - share), float(err)

    def interval(self, amount, h=0, edge="inside"):
        require(
            0 <= h < self.n and len(amount) == self.n and min(amount) > 0 and edge in ("inside", "trimmed"),
            "Dates",
        )
        d = np.array(amount, dtype=float) / self.scale
        if edge == "trimmed":
            d[:h] = 0
        left = np.r_[0.0, np.cumsum(d)]
        a = np.r_[0.0, np.cumsum(self.a)]
        i, j = np.triu_indices(self.n + 1, 1)
        # Dates 1..H truncated at the start are due within the first prefix.
        start = np.where(i == 0, 0, np.minimum(i + h, j))
        shortage = left[j] - left[start] - (a[j] - a[i])
        feasible = max(shortage) <= TOL
        z = {
            "feasible": bool(feasible),
            "shortfall": max(0.0, float(max(shortage) / sum(d))),
            "lower": None,
            "upper": None,
            "width": None,
            "max_gap": 0.0,
        }
        certificates = {}
        for upper, k in [(False, "lower"), (True, "upper")]:
            first = self.both(d, h, upper)
            second = self.one(d, h, upper)
            require(
                feasible == (first is not None) == (second is not None),
                "Full/one-source and completion cuts",
            )
            if feasible:
                v, witness, gap = first
                y, err = second
                z["max_gap"] = max(z["max_gap"], gap, err, abs(v - y))
                z[k] = v
                certificates[k] = witness
        if feasible:
            z["width"] = z["upper"] - z["lower"]
            require(
                -TOL < z["lower"] <= z["upper"] + TOL and z["upper"] <= 1 + TOL and z["max_gap"] < TOL,
                "Attainable bounds",
            )
        return z, certificates


def trade(home):
    source = home / "补采_贸易分国别/数据表/月度贸易对照.csv"
    return mapped(rows(source, read(doc("trade_extra"))["local_sha256"][source.name]), "month")


def input_records(home):
    raw = feed.mat.ledger(home)
    products = feed.products(home, raw)
    tr = trade(home)
    for win, prod, snap in product(feed.PLAN["periods"], feed.PLAN["production"], feed.PLAN["vintages"]):
        n = feed.mat.REF.index(feed.PLAN["periods"][win])
        part = raw[1 : n + 1]
        data = [tr[r["month"]] for r in part]
        w = win == "un_overlap"
        tag = "un" if w else "supplement"
        m = np.array([float(t[tag + "_M_t"]) for t in data])
        x = np.array([float(t[tag + "_X_t"]) for t in data])
        require(
            np.allclose(m - x, [v["world" if w else "net"] for v in part], atol=1.0e-8, rtol=0),
            "Gross and net trade",
        )
        q = np.array([t[prod] for t in part])
        S = np.array([t[snap + "_stock_t"] for t in raw[: n + 1]])
        yield {"window": win, "production": prod, "snapshot": snap}, (q, m, x, S), products[:n]


def cases(var, inputs, cathodes):
    q, m, x, s = inputs
    total = q + m - x - np.diff(s)
    combos = list(product(PLAN["opening_foreign_share"], PLAN["exports"]))
    for opening, exports in combos:
        main = opening is None and exports == "free"
        if not main and var["window"] != "book":
            continue
        model = Origin(q, m, x, s, opening, exports)
        spec = {**var, "opening": opening, "exports": exports}
        yield {**spec, "unit": "national", "route": "apparent", "lag": 0, "begin": "inside"}, model, total
        for unit in feed.PLAN["intensity"]:
            base, lo, six = feed.basket(cathodes, unit)
            for mode, amount in [("three", base), ("ordinary", base + lo), ("with_six", base + lo + six)]:
                for h, edge in PLAN["timings"]:
                    if main or (mode == "ordinary" and h == 0):
                        yield {**spec, "unit": unit, "route": mode, "lag": h, "begin": edge}, model, amount


def range_stats(cases):
    require(len(cases) > 0, "No cases")
    ok = [r for r in cases if r["feasible"]]
    result = {
        "scheduled": len(cases),
        "possible": len(ok),
        "includes_zero": sum(r["lower"] <= TOL for r in ok),
        "strict_positive": sum(r["lower"] > TOL for r in ok),
    }
    for k in ("lower", "upper", "width"):
        values = [r[k] for r in ok]
        result[k] = [min(values), max(values)] if values else None
    return result


def aggregate(allrows):
    free = feed.subset(allrows, opening=None, exports="free")
    national = []
    products = []
    for win in feed.PLAN["periods"]:
        block = feed.subset(free, window=win)
        national.append({"window": win, **range_stats(feed.subset(block, route="apparent"))})
        for name in feed.PLAN["routes"]:
            for h, edge in PLAN["timings"]:
                findings = range_stats(feed.subset(block, route=name, lag=h, begin=edge))
                products.append({"window": win, "route": name, "lag": h, "begin": edge, **findings})
    shifts = []
    for route, opening, exports in product(
        ["apparent", "ordinary"], PLAN["opening_foreign_share"], PLAN["exports"]
    ):
        found = feed.subset(allrows, window="book", lag=0, route=route, opening=opening, exports=exports)
        shifts.append({"route": route, "opening": opening, "exports": exports, **range_stats(found)})
    return national, products, shifts


def compute(home, out):
    feed.verify()
    results = []
    details = []
    for var, inputs, products in input_records(home):
        for design, model, amount in cases(var, inputs, products):
            r, cert = model.interval(amount, design["lag"], design["begin"])
            results.append({**design, **r})
            for side, v in cert.items():
                for k in range(model.n):
                    details.append(
                        {
                            **design,
                            "endpoint": side,
                            "month": feed.mat.REF[k + 1],
                            "opening_foreign": float(v["import_stock"][k] * model.scale),
                            "closing_foreign": float(v["import_stock"][k + 1] * model.scale),
                            **{
                                item: float(val[k] * model.scale)
                                for item, val in v.items()
                                if item != "import_stock"
                            },
                        }
                    )
    national, products, shifts = aggregate(results)
    receipt = {
        "sha256_lf": fingerprints(FILES),
        "scope": PLAN,
        "variants": len(results),
        "LPs": 4 * len(results),
        "endpoint_months": len(details),
        "infeasible": sum(not r["feasible"] for r in results),
        "zero_lag_cut_checks": 2 * sum(r["lag"] == 0 and r["feasible"] for r in results),
        "max_error": max(r["max_gap"] for r in results),
        "national": national,
        "cathodes": products,
        "assumptions": shifts,
        "closed_model_modified": False,
        "identifies_actual_import_allocation": False,
        "observation_is_independent_demand": False,
        "meaning": "The national calculation concerns a trade-adjusted residual. A feasible assignment of zero imports to the named products need not be observed or likely. These are accounting bounds under the stated coverage, timing, and product assumptions.",
    }
    check(receipt)
    return finish(
        private_directory(out),
        receipt,
        {"allocation_ranges.csv": results, "endpoint_witnesses.csv": details},
    )


def check(r):
    check_hashes(r, FILES)
    require(
        r["scope"] == PLAN
        and r["variants"] == 4 * 2 * 2 * (1 + 2 * 3 * 5) + 4 * 11 * 3
        and r["LPs"] == 4 * r["variants"]
        and r["max_error"] < TOL,
        "Programs",
    )
    require(
        len(r["national"]) == 4 and len(r["cathodes"]) == 60 and len(r["assumptions"]) == 24, "Completeness"
    )
    for val in [*r["national"], *r["cathodes"], *r["assumptions"]]:
        require(
            val["scheduled"] in (4, 8)
            and val["scheduled"] >= val["possible"] == val["includes_zero"] + val["strict_positive"],
            "Counts",
        )
        if val["possible"]:
            require(
                -TOL <= val["lower"][0] <= val["lower"][1] <= val["upper"][1] + TOL
                and -TOL <= val["width"][0] <= val["width"][1] <= 1 + TOL,
                "Range",
            )
        else:
            require(val["lower"] is None and val["upper"] is None, "Impossible")
    require(
        not r["closed_model_modified"]
        and not r["identifies_actual_import_allocation"]
        and not r["observation_is_independent_demand"],
        "Scope",
    )


def verify():
    r = read(audit("origin"))
    check(r)
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--home", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    require(bool(args.home) == bool(args.out), "Both paths")
    r = compute(args.home, args.out) if args.home else verify()
    print(json.dumps({k: r[k] for k in ("variants", "LPs", "infeasible", "max_error")}))
