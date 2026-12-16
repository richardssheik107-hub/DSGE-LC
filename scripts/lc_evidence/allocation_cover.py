"""Joint named-source and stock-coverage frontiers with a changing residual denominator."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from . import allocation, feed, origin, stock_cover, technology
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

SPEC = HERE / "allocation_cover_scope.json"
PLAN = read(SPEC)
TOL = PLAN["tolerance"]
K = stock_cover.PLAN["multipliers"]
C = allocation.PLAN["ceilings"]
FILES = list(
    dict.fromkeys(
        [
            *stock_cover.FILES,
            *allocation.FILES,
            audit("allocation"),
            audit("stock_cover"),
            SPEC,
            Path(__file__).resolve(),
        ]
    )
)


def bounds(m, d, h):
    require(len(d) == m.n and 0 <= h < m.n and min(d) >= 0 and sum(d) > 0 and min(m.s) > 0, "Dated input")
    require(m.opening is None and m.exports == "free", "Free sources")
    due = np.cumsum(d)
    return due, due[np.minimum(np.arange(m.n) + h, m.n - 1)]


def endpoint(m, d, fixed, k, c):
    opening = m.s[0] * (1 if fixed else k)
    rest = (1 - c) * (sum(m.m - m.x) - k * m.s[-1]) + c * (sum(d) - sum(m.q) - opening)
    return max(0.0, float(rest / sum(d)))


class Ledger:
    def __init__(self, m, d, h, fixed):
        self.m, self.d, self.h, self.fixed = m, d, h, fixed
        n = m.n
        due, early = bounds(m, d, h)
        # Domestic and imported stocks; re-exports; named and other flows by source; k.
        size = 7 * n + 3
        eye = np.eye(size)
        w, z = np.split(eye[: 2 * n + 2], 2)
        e, g, j, f, b = np.split(eye[2 * n + 2 : -1], 5)
        t = z + w
        u = np.cumsum(g + j, axis=0)
        self.E = np.vstack([np.diff(z, axis=0) + e + g + f, np.diff(w, axis=0) - e + j + b])
        self.rhs = np.r_[m.m, m.q - m.x]
        self.B = np.vstack([-t, t - m.s[:, None] * eye[-1], -u, u, np.zeros(size)])
        self.b = np.r_[-m.s, np.zeros(n + 1), -due, early, 0.0]
        if fixed:
            self.B[n + 1, -1] = 0
            self.b[n + 1] = m.s[0]
        self.other = f.sum(axis=0)
        self.total = (f + b).sum(axis=0)
        self.foreign = g.sum(axis=0)
        self.level = eye[-1]
        self.lo = np.zeros(size)
        self.lo[-1] = 1
        self.hi = np.full(size, np.inf)
        self.hi[2 * n + 2 : 3 * n + 2] = m.x

    def solve(self, c, k=None):
        """Finite k: minimize assigned foreign use. Otherwise require it to be zero."""
        require(0 <= c <= 1 and (k is None or k >= 1), "Bounds")
        self.B[-1] = self.other - c * self.total
        high = self.hi.copy()
        if k is None:
            high[self.foreign > 0] = 0.0
        else:
            high[-1] = k
        ans = origin.lp(
            self.level if k is None else self.foreign, self.B, self.b, self.E, self.rhs, self.lo, high
        )
        if ans is None:
            return None, 0.0, {}
        v, error = ans
        m = self.m
        n = m.n
        w, z = np.split(v[: 2 * n + 2], 2)
        e, g, j, f, b = np.split(v[2 * n + 2 : -1], 5)
        t = z + w
        other = m.q + m.m - m.x - np.diff(t) - g - j
        x = float(g.sum() / sum(self.d))
        error = max(
            error,
            allocation.fifo(g + j, self.d, self.h),
            max(abs(f + b - other)),
            abs(sum(other) - (sum(m.q + m.m - m.x) + t[0] - t[-1] - sum(self.d))),
            max(abs(m.q - m.x + e - np.diff(w) - j - b)),
            max(abs(m.m - e - np.diff(z) - g - f)),
            sum(f) - c * sum(other),
            max(m.s - t),
            max(t - v[-1] * m.s),
            endpoint(m, self.d, self.fixed, v[-1], c) - x,
        )
        if k is None:
            error = max(error, abs(x), abs(max(t / m.s) - v[-1]))
        if self.fixed:
            error = max(error, abs(t[0] - m.s[0]))
        require(error < TOL, "Ledger replay")
        detail = {
            "opening_domestic": w[:-1],
            "closing_domestic": w[1:],
            "opening_foreign": z[:-1],
            "closing_foreign": z[1:],
            "reexport": e,
            "named_foreign": g,
            "named_domestic": j,
            "other_foreign": f,
            "other_domestic": b,
            "completed_input": self.d,
        }
        return (float(v[-1]) if k is None else x), float(error), detail


def reduced(m, d, h, fixed, c):
    """Eliminate both origins and re-exports when testing domestic-only sourcing."""
    due, early = bounds(m, d, h)
    n = m.n
    eye = np.eye(2 * n + 2)
    t = eye[: n + 1]
    u = eye[n + 1 : -1]
    cum = np.vstack([0 * eye[0], u.cumsum(axis=0)])
    i, j = np.triu_indices(n + 1, 1)
    q = np.r_[0.0, m.q.cumsum()]
    net = m.m - m.x
    # Residual >= 0. Interval domestic availability. Cumulative required foreign uses.
    A = np.vstack(
        [
            t - m.s[:, None] * eye[-1],
            np.diff(t, axis=0) + u,
            -cum[1:],
            cum[1:],
            cum[j] - cum[i] - t[i],
            -t[1:] + c * (t[-1] - t[0]),
        ]
    )
    b = np.r_[
        np.zeros(n + 1),
        m.q + net,
        -due,
        early,
        q[j] - q[i],
        c * (q[-1] + sum(net) - sum(d)) - np.cumsum(net),
    ]
    lo = np.r_[m.s, np.zeros(n), 1.0]
    hi = np.full(len(lo), np.inf)
    if fixed:
        hi[0] = m.s[0]
    ans = origin.lp(eye[-1], A, b, None, None, lo, hi)
    if ans is None:
        return None, 0.0
    v, err = ans
    T = v[: n + 1]
    use = v[n + 1 : -1]
    residual = m.q + net - np.diff(T) - use
    req = np.r_[0.0, np.cumsum(net)] - T
    for j in range(n - 1, -1, -1):
        req[j] = max(req[j], req[j + 1] - residual[j])
    F = np.maximum.accumulate(np.maximum(req, 0.0))
    Z = np.r_[0.0, np.cumsum(net)] - F
    err = max(
        err,
        allocation.fifo(use, d, h),
        F[0],
        -min(Z),
        max(Z - T),
        max(np.diff(F) - residual),
        F[-1] - c * sum(residual),
        max(abs(m.q - np.diff(T - Z) - use - residual + np.diff(F))),
    )
    require(err < TOL, "Alternative construction")
    return float(v[-1]), float(err)


def compare(a, b):
    require((a is None) == (b is None), "Feasible sets disagree")
    if a is not None:
        close(a, b, TOL)


def cases(m, record, d):
    h = record["lag"]
    tests = []
    thresholds = []
    witnesses = []
    error = 0.0
    labels = {k: record[k] for k in ("window", "snapshot", "production", "case", "lag", "begin")}
    for fixed in [False, True]:
        a = Ledger(m, d, h, fixed)
        for c in C:
            spec = {**labels, "opening_fixed": fixed, "ceiling": c}
            level, e, v = a.solve(c)
            alt, err = reduced(m, d, h, fixed, c)
            compare(level, alt)
            if not h and c == 0:
                compare(level, stock_cover.backward(m, d, fixed)[0])
            error = max(error, e, err, abs(level - alt) if level is not None else 0.0)
            thresholds.append({**spec, "multiple": level, "reduced": alt, "error": max(e, err)})
            # Retain dated witnesses for the threshold and the joint twofold stress.
            for k in K:
                x, gap, detail = a.solve(c, k)
                require(x is not None, "Fixed-stock feasibility lost")
                require((x <= TOL) == (level is not None and level <= k + TOL), "Threshold mismatch")
                floor = endpoint(m, d, fixed, k, c)
                error = max(error, gap, floor - x)
                if k == 1:
                    compare(x, allocation.ceiling(record, c))
                    error = max(error, abs(x - allocation.ceiling(record, c)))
                tests.append(
                    {
                        **spec,
                        "multiple": k,
                        "minimum": x,
                        "endpoint_floor": floor,
                        "dated_excess": x - floor,
                        "error": gap,
                    }
                )
                if k == 2 and c == 0.5:
                    witnesses.extend(daily(spec, m, detail, "double"))
            if v:
                witnesses.extend(daily(spec, m, v, "zero_threshold"))
    return tests, thresholds, witnesses, error


def daily(spec, m, v, label):
    for i in range(m.n):
        yield {
            **spec,
            "test": label,
            "month": feed.mat.REF[i + 1],
            **{k: float(a[i] * m.scale) for k, a in v.items()},
        }


def span(values):
    return [min(values), max(values)] if values else None


def summarize(tests, thresholds):
    def group(rows):
        result = {}
        for r in rows:
            key = (
                r["window"],
                r["lag"],
                r["begin"],
                "survey" if r["case"] == "survey" else "issuer",
                r["opening_fixed"],
                r["ceiling"],
            )
            result.setdefault(key, []).append(r)
        return result

    first = group(tests)
    second = group(thresholds)
    results = []
    for (win, lag, begin, case, fixed, c), vs in second.items():
        aa = [r["multiple"] for r in vs if r["multiple"] is not None]
        relevant = first[win, lag, begin, case, fixed, c]
        bands = []
        for k in K:
            t = [s["minimum"] for s in relevant if s["multiple"] == k]
            require(len(t) == len(vs), "Complete grid")
            bands.append(span(t))
        results.append(
            {
                "window": win,
                "lag": lag,
                "begin": begin,
                "basis": case,
                "opening_fixed": fixed,
                "cap": c,
                "settings": len(vs),
                "attainable_zero": len(aa),
                "critical": span(aa),
                "lower_by_k": bands,
            }
        )
    return results


def compute(home, out):
    known = allocation.verify()
    stock_cover.verify()
    factors = technology.factors()
    tests, thresholds, paths = [], [], []
    error = 0.0
    for spec, inputs, products in origin.input_records(home):
        m = origin.Origin(*inputs)
        z = technology.matrix(products)
        for r in feed.subset(known["polygons"], **spec):
            d = z @ factors[r["case"]] / m.scale
            if r["begin"] == "trimmed":
                d[: r["lag"]] = 0
            close(float(d.sum() / sum(m.a)), r["alpha"], TOL)
            table, levels, witness, err = cases(m, r, d)
            tests.extend(table)
            thresholds.extend(levels)
            paths.extend(witness)
            error = max(err, error)
    record = {
        "sha256_lf": fingerprints(FILES),
        "scope": PLAN,
        "multipliers": K,
        "caps": C,
        "grid": len(tests),
        "levels": len(thresholds),
        "witness_months": len(paths),
        "error": error,
        "threshold_infeasible": sum(v["multiple"] is None for v in thresholds),
        "above_endpoint": sum(v["dated_excess"] > TOL for v in tests),
        "summaries": summarize(tests, thresholds),
        "estimated_shares": False,
        "changed_market_clearing": False,
    }
    check(record)
    return finish(
        private_directory(out),
        record,
        {
            "minimum_load.csv": tests,
            "critical_coverage.csv": thresholds,
            "joint_stock_witnesses.csv": paths,
        },
    )


def check(r):
    check_hashes(r, FILES)
    require(
        r["scope"] == PLAN
        and r["multipliers"] == K
        and r["caps"] == C
        and r["grid"] == 14400
        and r["levels"] == 2400
        and r["error"] < TOL
        and not r["estimated_shares"]
        and not r["changed_market_clearing"],
        "Experiment scope",
    )
    prior = read(audit("allocation"))["summary"]
    rows = r["summaries"]
    require(len(rows) == 400 and 0 <= r["above_endpoint"] <= r["grid"], "Summary size")
    failures = 0
    for p, fixed in product(prior, (False, True)):
        entry = feed.subset(
            rows, window=p["window"], lag=p["lag"], begin=p["begin"], basis=p["basis"], opening_fixed=fixed
        )
        require([s["cap"] for s in entry] == C, "Ceilings")
        for i, s in enumerate(entry):
            require(s["settings"] == p["settings"] and 0 <= s["attainable_zero"] <= s["settings"], "Count")
            failures += s["settings"] - s["attainable_zero"]
            v = np.array(s["lower_by_k"])
            require(
                v.shape == (len(K), 2)
                and np.min(v) >= -TOL
                and np.max(v) <= 1 + TOL
                and np.min(v[:, 1] - v[:, 0]) >= -TOL
                and np.max(np.diff(v, axis=0)) < TOL
                and np.max(abs(v[0] - p["min_named_by_cap"][i])) < TOL,
                "Wider inventory and measured baseline",
            )
            if i:
                require(
                    np.max(v - np.array(entry[i - 1]["lower_by_k"])) < TOL,
                    "More flexible residual sourcing",
                )
            require((s["critical"] is None) == (s["attainable_zero"] == 0), "No unmarked failures")
            for j, k in enumerate(K):
                any_zero = s["attainable_zero"] > 0 and s["critical"][0] <= k + TOL
                all_zero = s["attainable_zero"] == s["settings"] and s["critical"][1] <= k + TOL
                require((v[j, 0] <= TOL) == any_zero and (v[j, 1] <= TOL) == all_zero, "Extrema agree")
    require(failures == r["threshold_infeasible"], "All cases kept")


def verify():
    r = read(audit("allocation_cover"))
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
            {k: result[k] for k in ("grid", "levels", "above_endpoint", "threshold_infeasible", "error")}
        )
    )
