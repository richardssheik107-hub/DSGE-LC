"""Certify the joint foreign-origin shares of named products and all remaining use."""

import argparse
import json
from itertools import combinations, product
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
    private_directory,
    read,
    require,
)

SPEC = HERE / "allocation_scope.json"
PLAN = read(SPEC)
FILES = [*technology.FILES, audit("technology"), SPEC, Path(__file__).resolve()]
TOL = PLAN["tolerance"]
CASES = ("issuer_low", "issuer_high", "survey")


def vertices(alpha, named, national):
    """Intersection of the individual bounds and the two accounting half-planes."""
    require(0 < alpha < 1, "Both uses must be positive")
    mat = np.array([[1, 0], [0, 1], [alpha, 1 - alpha]])
    H = np.vstack([mat, -mat])
    b = np.array([named[1], 1, national[1], -named[0], 0, -national[0]])
    result = []
    for i, j in combinations(range(6), 2):
        if j - i == 3:
            continue
        p = np.linalg.solve(H[[i, j]], b[[i, j]])
        if max(H @ p - b) <= 1e-11 and all(max(abs(p - q)) > 1e-11 for q in result):
            result.append(p)
    require(len(result) >= 1, "Empty outer polygon")
    return result


def ceiling(row, cap):
    """Lowest named share when residual origin is bounded above in the aggregate."""
    require(0 <= cap <= 1, "Residual share ceiling")
    a = row["alpha"]
    x = max(row["named"][0], (row["national"][0] - cap * (1 - a)) / a)
    if x > row["named"][1] + TOL or a * x > row["national"][1] + TOL:
        return None
    return x


def rest(row, x):
    """Feasible share range in the remaining uses conditional on the assigned share."""
    a = row["alpha"]
    if not row["named"][0] - TOL <= x <= row["named"][1] + TOL:
        return None
    lo, hi = [(v - a * x) / (1 - a) for v in row["national"]]
    return (max(0.0, lo), min(1.0, hi)) if max(0.0, lo) <= min(1.0, hi) + TOL else None


def fifo(u, d, lag):
    """Ordered input and completion quantile intervals intersect at allocated mass."""
    end = np.cumsum(u)
    due = np.cumsum(d)
    start = np.r_[0.0, end[:-1]]
    prior = np.r_[0.0, due[:-1]]
    w = np.maximum(0, np.minimum(end[:, None], due) - np.maximum(start[:, None], prior))
    i, j = np.indices(w.shape)
    gap = float(
        max(abs(w.sum(axis=0) - d).max(), abs(w.sum(axis=1) - u).max(), np.sum(w[(i > j) | (i + lag < j)]))
    )
    require(gap < TOL, "Unmet, late or premature allocation")
    return gap


class Joint:
    """LP in foreign stock, re-exports, total foreign, assigned foreign and assigned use."""

    def __init__(self, m, d, lag):
        n = m.n
        require(len(d) == n and 0 <= lag < n and min(d) >= 0, "Dated inputs")
        require(m.opening is None and m.exports == "free", "Unknown initial and export origins only")
        self.m, self.d, self.lag = m, d, lag
        self.D = sum(d)
        self.R = sum(m.a) - self.D
        require(min(self.D, self.R) > TOL, "Two non-empty buckets")
        self.alpha = float(self.D / sum(m.a))
        # 0 <= assigned foreign <= assigned use, foreign
        # foreign - assigned foreign <= apparent use - assigned use
        eye = np.eye(5 * n + 1)
        z = eye[: n + 1]
        reexport, f, g, u = np.split(eye[n + 1 :], 4)
        self.A = np.diff(z, axis=0) + reexport + f
        self.B = np.vstack((g - u, g - f, f - g + u, np.cumsum(u, axis=0), -np.cumsum(u, axis=0)))
        cum = np.cumsum(d)
        self.b = np.r_[np.zeros(2 * n), m.a, cum[np.minimum(np.arange(n) + lag, n - 1)], -cum]
        self.hi = np.r_[m.s, m.x, m.a, m.a, m.a]
        self.lo = np.zeros_like(self.hi)
        self.named = g.sum(axis=0)
        self.other = (f - g).sum(axis=0)

    def witness(self, x, y):
        sol = origin.lp(
            self.lo,
            self.B,
            self.b,
            np.vstack((self.A, self.named, self.other)),
            np.r_[self.m.m, x * self.D, y * self.R],
            self.lo,
            self.hi,
        )
        require(sol is not None, "Outer vertex unattainable. Do not report this polygon.")
        v, gap = sol
        n, m = self.m.n, self.m
        z = v[: n + 1]
        export, f, g, u = np.split(v[n + 1 :], 4)
        parts = {
            "named_foreign": g,
            "named_domestic": u - g,
            "other_foreign": f - g,
            "other_domestic": m.a - u - f + g,
        }
        gap = max(
            gap,
            fifo(u, self.d, self.lag),
            -min(min(a) for a in parts.values()),
            max(abs(m.m - export - np.diff(z) - f)),
            max(
                abs(
                    m.q
                    - m.x
                    + export
                    - np.diff(m.s - z)
                    - parts["named_domestic"]
                    - parts["other_domestic"]
                )
            ),
            abs(sum(g) / self.D - x),
            abs(sum(f - g) / self.R - y),
        )
        require(gap < TOL, "Violation of stock, origins or timing")
        witness = {
            "import_stock_start": z[:-1],
            "import_stock_end": z[1:],
            "reexport": export,
            "assigned": u,
            "completion_load": self.d,
            **parts,
        }
        return float(gap), witness

    def direct(self, cap):
        sol = origin.lp(
            self.named,
            np.vstack((self.B, self.other)),
            np.r_[self.b, cap * self.R],
            self.A,
            self.m.m,
            self.lo,
            self.hi,
        )
        if sol is None:
            return None, 0.0
        v, err = sol
        return float(self.named @ v / self.D), err


def interval(m, d, h):
    answers = [m.one(d, h, b) for b in (False, True)]
    require(all(v is not None for v in answers), "Infeasible dated source assignment")
    bounds = [x[0] for x in answers]
    # Exactly zero/one can carry last-bit errors from subtraction. Keep the raw values.
    require(-TOL <= bounds[0] <= bounds[1] + TOL and bounds[1] <= 1 + TOL, "Share bounds")
    return bounds, max(x[1] for x in answers)


def evaluate(m, detailed, case, d, lag, begin, national):
    spec = {**detailed, "case": case, "lag": lag, "begin": begin}
    model = Joint(m, d, lag)
    named, error = interval(m, d, lag)
    points = vertices(model.alpha, named, national)
    logs = []
    for index, (x, y) in enumerate(points):
        err, wit = model.witness(x, y)
        error = max(err, error)
        for t in range(m.n):
            logs.append(
                {
                    **spec,
                    "vertex": index,
                    "x": float(x),
                    "y": float(y),
                    "month": feed.mat.REF[t + 1],
                    **{k: float(v[t] * m.scale) for k, v in wit.items()},
                }
            )
    row = {**spec, "alpha": model.alpha, "named": named, "national": national, "vertices": len(points)}
    checks = []
    for c in PLAN["ceilings"]:
        x, err = model.direct(c)
        y = ceiling(row, c)
        require((x is None) == (y is None), "Ceiling feasibility")
        error = max(error, err, abs(x - y) if x is not None else 0)
        checks.append({**spec, "other_cap": c, "min_named": y, "linear_program": x, "certificate_gap": err})
    require(error < TOL, "Joint ceiling or witness mismatch")
    return row, logs, checks, error


def section(items, k):
    vals = [r for r in items if r is not None]
    require(len(vals) == k, "Expected all reference caps to admit some named share in the tested calendars")
    return [min(vals), max(vals)]


def summary(data):
    groups = []
    for win, (lag, begin), label in product(
        feed.PLAN["periods"], origin.PLAN["timings"], ["issuer", "survey"]
    ):
        part = feed.subset(data, window=win, lag=lag, begin=begin)
        block = [r for r in part if (r["case"] == "survey") == (label == "survey")]
        n = len(block)
        require(n == (4 if label == "survey" else 8), "Design coverage")
        zero = [s[0] for r in block if (s := rest(r, 0)) is not None]
        groups.append(
            {
                "window": win,
                "lag": lag,
                "begin": begin,
                "basis": label,
                "settings": n,
                "possible_without_imports": len(zero),
                "other_min_if_none": [min(zero), max(zero)] if zero else None,
                "min_named_by_cap": [section([ceiling(r, k) for r in block], n) for k in PLAN["ceilings"]],
            }
        )
    return groups


def compute(home, out):
    technology.verify()
    factors = technology.factors()
    rows, details, tests = [], [], []
    error = 0.0
    for settings, inputs, products in origin.input_records(home):
        m = origin.Origin(*inputs)
        national, err = interval(m, m.a, 0)
        error = max(error, err)
        z = technology.matrix(products)
        for k, (h, b) in product(CASES, origin.PLAN["timings"]):
            d = z @ factors[k] / m.scale
            if b == "trimmed":
                d[:h] = 0
            row, log, checks, gap = evaluate(m, settings, k, d, h, b, national)
            error = max(error, gap)
            rows.append(row)
            details.extend(log)
            tests.extend(checks)
    r = {
        "sha256_lf": fingerprints(FILES),
        "scope": PLAN,
        "settings": len(rows),
        "polygons": rows,
        "summary": summary(rows),
        "vertices": sum(a["vertices"] for a in rows),
        "vertex_months": len(details),
        "direct_tests": len(tests),
        "max_error": error,
        "uses_model_estimates": False,
        "actual_sector_shares_observed": False,
    }
    check(r)
    return finish(private_directory(out), r, {"joint_witnesses.csv": details, "ceiling_replay.csv": tests})


def check(r):
    check_hashes(r, FILES)
    data = r["polygons"]
    require(
        r["scope"] == PLAN
        and r["max_error"] < TOL
        and r["settings"] == len(data) == 240
        and not r["uses_model_estimates"]
        and not r["actual_sector_shares_observed"],
        "Scope",
    )
    periods = feed.PLAN["periods"]
    grid = set(
        product(
            periods,
            feed.PLAN["production"],
            feed.PLAN["vintages"],
            CASES,
            [tuple(k) for k in origin.PLAN["timings"]],
        )
    )
    count = 0
    active = 0
    for q in data:
        key = (q["window"], q["production"], q["snapshot"], q["case"], (q["lag"], q["begin"]))
        require(key in grid, "Invalid/repeated design")
        grid.remove(key)
        for k in ["national", "named"]:
            a, b = q[k]
            require(-TOL <= a <= b + TOL and b <= 1 + TOL, "Unit share")
        v = vertices(q["alpha"], q["named"], q["national"])
        require(len(v) == q["vertices"], "Vertex count")
        count += len(v)
        active += len(v) * feed.mat.REF.index(periods[q["window"]])
        for cap in PLAN["ceilings"]:
            x = ceiling(q, cap)
            require(x is not None and rest(q, x)[0] <= cap + TOL, "Joint feasibility")
    require(
        not grid
        and count == r["vertices"]
        and active == r["vertex_months"]
        and r["direct_tests"] == len(data) * len(PLAN["ceilings"])
        and r["summary"] == summary(data),
        "Coverage",
    )
    prior = read(audit("technology"))["summary"]
    for p in prior:
        part = feed.subset(data, **{k: p[k] for k in ("window", "lag", "begin", "case")})
        require(p["possible"] == len(part) == 4, "No excluded allocations")
        for i, tag in enumerate(("lower", "upper")):
            for func, j in [(min, 0), (max, 1)]:
                close(func(s["named"][i] for s in part), p[tag][j], TOL)
        if p["begin"] == "inside":
            close(min(s["alpha"] for s in part), p["end_to_end_use_ratio"][0], TOL)
            close(max(s["alpha"] for s in part), p["end_to_end_use_ratio"][1], TOL)
    for p in read(audit("origin"))["national"]:
        part = feed.subset(data, window=p["window"])
        for i, tag in enumerate(("lower", "upper")):
            close(min(s["national"][i] for s in part), p[tag][0], TOL)
            close(max(s["national"][i] for s in part), p[tag][1], TOL)


def verify():
    r = read(audit("allocation"))
    check(r)
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--home", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    require(bool(args.home) == bool(args.out), "Both paths")
    result = compute(args.home, args.out) if args.home else verify()
    print(
        json.dumps(
            {k: result[k] for k in ("settings", "vertices", "vertex_months", "direct_tests", "max_error")}
        )
    )
