"""How much carbonate use in NCM622 could be accommodated, by origin and timing?"""

import argparse
import json
from collections import deque
from itertools import product
from pathlib import Path

import numpy as np

from . import feed, origin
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

SPEC = HERE / "mix_scope.json"
PLAN = read(SPEC)
TOL = PLAN["tolerance"]
EPS = 1.0e-11
FILES = [*origin.FILES, HERE / "origin.py", audit("origin"), SPEC, Path(__file__).resolve()]


class Flow:
    """Independent augmenting paths and a finite min-cut certificate."""

    def __init__(self, m, b, w, h, trade):
        n = m.n
        self.rows = n
        self.source, self.sink = 3 * n, 3 * n + 1
        self.b, self.w = b, w
        self.capacity = np.zeros((3 * n + 2, 3 * n + 2))
        enough = 1 + np.sum(b + w)
        for t in range(n):
            self.capacity[self.source, t] = enough if trade else m.q[t] + (m.s[0] if t == 0 else 0)
            if t + 1 < n:
                self.capacity[t, t + 1] = m.s[t + 1] if not trade else 0.0
            self.capacity[t, n + t] = m.a[t]
            for j in range(t, min(n, t + h + 1)):
                self.capacity[n + t, 2 * n + j] = enough
        self.out = np.arange(2 * n, 3 * n)
        adj = self.capacity + self.capacity.T
        adj[self.out, self.sink] = adj[self.sink, self.out] = 1.0
        self.link = [np.flatnonzero(row).tolist() for row in adj]
        self.demand = self.flow = None

    def solve(self, theta, keep=False):
        if not keep:
            self.flow = np.zeros_like(self.capacity)
        else:
            require(np.min(self.b + theta * self.w - self.demand) >= 0, "No release of assigned base loads")
        self.demand = self.b + theta * self.w
        C = self.capacity
        C[self.out, self.sink] = self.demand
        # Skew-symmetric flow. Search stops at the first visit to the sink.
        f = self.flow
        while True:
            previous = [-1] * len(f)
            previous[self.source] = self.source
            queue = deque([self.source])
            while queue and previous[self.sink] < 0:
                a = queue.popleft()
                for b in self.link[a]:
                    if previous[b] == -1 and C[a, b] - f[a, b] > EPS:
                        previous[b] = a
                        queue.append(b)
                        if b == self.sink:
                            break
            if previous[self.sink] < 0:
                break
            i = self.sink
            path = []
            while i != self.source:
                j = previous[i]
                path.append((j, i))
                i = j
            value = min(C[a, b] - f[a, b] for a, b in path)
            for a, b in path:
                f[a, b] += value
                f[b, a] -= value
        R = np.array(previous) >= 0
        outside = ~R[self.out]
        used = f[self.out, self.sink].copy()
        cut = np.sum(C[R, :][:, ~R])
        const = cut - self.demand[~outside].sum()
        require(max(abs(f.sum(axis=1)[: self.source])) < TOL and np.max(f - C) < TOL, "Conservation")
        close(cut, used.sum(), TOL)
        return used, const, outside

    def boundary(self, flexible):
        used, constant, outside = self.solve(0)
        if np.max(self.b - used) > TOL:
            return None, None, outside, 0
        theta = 1.0
        if flexible:
            used, constant, outside = self.solve(1, True)
            require(np.min(used - self.b) >= -TOL, "Lost mandatory demand")
            return float((used - self.b).sum() / self.w.sum()), used, outside, 1
        active = np.zeros(self.rows, dtype=bool)
        for count in range(1, 4 * self.rows + 4):
            used, constant, outside = self.solve(theta)
            if np.max(self.demand - used) < TOL:
                return float(theta), used, active, count
            require(np.any(outside), "Nonempty cut")
            value = (constant - self.b[outside].sum()) / self.w[outside].sum()
            require(-TOL <= value < theta, "Improving dual bound")
            active = outside
            theta = max(0.0, value)
        raise ValueError("Unresolved parametric cut")


def reduced(m, b, w, h, trade, flexible):
    # Variables: stock 0..n, total use by date and either monthly or common route fractions.
    n = m.n
    t = np.arange(n)
    use = n + 1 + t
    width = 2 * n + 1 + (n if flexible else 1)
    end = slice(2 * n + 1, width)
    lo = np.zeros(width)
    hi = np.r_[m.s, m.a, np.ones(n if flexible else 1)]
    obj = np.zeros(width)
    obj[end] = -w / w.sum() if flexible else -1
    # Optional quantity enters both cumulative bounds.
    T = np.tril(np.ones((n, n)))
    late = np.minimum(t + h, n - 1)
    add = np.diag(w) if flexible else w[:, None]
    B = np.zeros((3 * n, width))
    B[t, t] = -1
    B[t, t + 1] = 1
    B[t, use] = 1
    B[n : 2 * n, use] = T
    B[2 * n :, use] = -T
    B[n : 2 * n, end] = -(T @ add)[late, :]
    B[2 * n :, end] = T @ add
    prefix = np.cumsum(b)
    rhs = np.r_[m.a if trade else m.q, prefix[late], -prefix]
    if trade:
        hi[: n + 1] = 0
    out = origin.lp(obj, B, rhs, None, None, lo, hi)
    if out is None:
        return None, None, 0.0
    sol, err = out
    return float(-obj @ sol), b + add @ sol[end], err


def full(m, b, w, h, trade, flexible):
    """Independent constrained physical network with both origin accounts."""
    n = m.n
    pairs = [(s, t) for t in range(n) for s in range(max(0, t - h), t + 1)]
    k = len(pairs)
    start = 4 * n + 1
    switch = start + 2 * k
    width = switch + (n if flexible else 1)
    lo = np.zeros(width)
    hi = np.full(width, np.inf)
    hi[: n + 1] = m.s
    hi[n + 1 : 2 * n + 1] = m.x
    hi[switch:] = 1.0
    if not trade:
        hi[start : start + k] = 0.0
    E = np.zeros((3 * n, width))
    rhs = np.r_[m.m, m.q - m.x - np.diff(m.s), b]
    for i in range(n):
        E[i, i] = -1
        E[i, i + 1] = 1
        E[i, n + 1 + i] = 1
        E[i + n, :] = -E[i, :]
        E[i, 2 * n + 1 + i] = 1
        E[i + n, 3 * n + 1 + i] = 1
        E[2 * n + i, switch + (i if flexible else 0)] = -w[i]
    for i, (s, t) in enumerate(pairs, start):
        E[s, i] = E[s + n, i + k] = E[2 * n + t, i] = E[2 * n + t, i + k] = 1
    obj = np.zeros(width)
    obj[switch:] = -w / w.sum() if flexible else -1
    result = origin.lp(obj, None, None, E, rhs, lo, hi)
    if result is None:
        return None, None, 0.0
    sol, err = result
    return float(-obj @ sol), b + sol[switch:] * w, err


def limits(m, base, six, h, trade, flexible):
    require(
        m.opening is None
        and m.exports == "free"
        and 0 <= h < m.n
        and len(base) == len(six) == m.n
        and min(base) > 0
        and min(six) > 0,
        "Route menu",
    )
    b, w = base / m.scale, six / m.scale
    result, allocation, err = full(m, b, w, h, trade, flexible)
    comparison, alt, err2 = reduced(m, b, w, h, trade, flexible)
    cut, flow, active, steps = Flow(m, b, w, h, trade).boundary(flexible)
    require((result is None) == (comparison is None) == (cut is None), "Same feasibility")
    gap = max(err, err2)
    if result is not None:
        gap = max(gap, abs(result - comparison), abs(cut - result))
        for v in (allocation, alt, flow):
            require(min(v - b) >= -TOL and max(v - b - w) <= TOL, "Route capacities")
            close(float((v - b).sum() / w.sum()), result, TOL)
    if h == 0 and not flexible:
        exact = float(min(1.0, min((m.a - b) / w)))
        if not trade:
            network = feed.Network(m.q, m.m - m.x, m.s, 0)
            exact = min(exact, network.upper(b, w, False)[0])
        require(
            (result is None and exact < -TOL) or (result is not None and abs(result - exact) < TOL),
            "Contemporaneous certificate",
        )
    require(gap < TOL, "Agreement")
    return {
        "possible": result is not None,
        "fraction": result,
        "max_gap": float(gap),
        "steps": steps,
        "tight_indices": ",".join(str(i) for i in np.flatnonzero(active)),
    }, allocation


def summarize(results):
    def build(group):
        v = [r["fraction"] for r in group if r["possible"]]
        return {
            "cases": len(group),
            "possible": len(v),
            "low": min(v, default=None),
            "high": max(v, default=None),
            "all_six": sum(y >= 1 - TOL for y in v),
            "none_possible": len(group) - len(v),
        }

    summary = []
    for win, h, trade, kind in product(feed.PLAN["periods"], PLAN["lags"], [False, True], PLAN["patterns"]):
        k = {"window": win, "lag": h, "imports_allowed": trade, "pattern": kind}
        summary.append({**k, **build(feed.subset(results, **k))})
    return summary


def compute(home, out):
    origin.verify()
    table = []
    evidence = []
    for spec, inputs, cat in origin.input_records(home):
        m = origin.Origin(*inputs)
        for unit in feed.PLAN["intensity"]:
            base, low, six = feed.basket(cat, unit)
            prev = {}
            for h, trade, pattern in product(PLAN["lags"], [False, True], PLAN["patterns"]):
                design = {**spec, "unit": unit, "lag": h, "imports_allowed": trade, "pattern": pattern}
                bound, v = limits(m, base + low, six, h, trade, pattern == "flexible")
                table.append({**design, **bound})
                for x in ((h - 1, trade, pattern), (h, False, pattern), (h, trade, "constant")):
                    if x in prev and prev[x]["possible"]:
                        require(
                            bound["possible"] and bound["fraction"] >= prev[x]["fraction"] - TOL,
                            "Nested sets",
                        )
                prev[h, trade, pattern] = bound
                if v is not None:
                    frac = (v * m.scale - base - low) / six
                    require(max(frac) <= 1 + TOL and min(frac) >= -TOL, "Assigned fractions")
                    if pattern == "constant":
                        require(max(abs(frac - bound["fraction"])) < TOL, "Constant route assumption")
                    for f, c in zip(frac, cat, strict=True):
                        evidence.append({**design, "month": c["month"], "example_share": float(f)})
    r = {
        "sha256_lf": fingerprints(FILES),
        "scope": PLAN,
        "designs": len(table),
        "LPs": 2 * len(table),
        "flow_runs": sum(1 + x["steps"] for x in table),
        "max_gap": max(x["max_gap"] for x in table),
        "infeasible_at_zero": sum(not x["possible"] for x in table),
        "summary": summarize(table),
        "actual_share_estimated": False,
        "new_shock": False,
        "claim": "Permissible route ranges under stated timing and accounting hypotheses. Witnesses are examples and do not measure actual production or sourcing.",
    }
    verify_info(r)
    return finish(private_directory(out), r, {"thresholds.csv": table, "witnesses.csv": evidence})


def verify_info(r):
    check_hashes(r, FILES)
    require(
        r["scope"] == PLAN
        and r["designs"] == 4 * 2 * 2 * 2 * 3 * 2 * 2
        and r["LPs"] == 2 * r["designs"]
        and r["max_gap"] < TOL
        and len(r["summary"]) == 48,
        "Complete design",
    )
    require(sum(x["none_possible"] for x in r["summary"]) == r["infeasible_at_zero"], "No omitted cases")
    for stat in r["summary"]:
        require(
            stat["cases"] == 8 == stat["possible"] + stat["none_possible"]
            and stat["all_six"] <= stat["possible"],
            "By group",
        )
        if stat["possible"]:
            require(-TOL <= stat["low"] <= stat["high"] <= 1 + TOL, "Admissible fraction")
        else:
            require(stat["low"] is None and stat["high"] is None, "No share")
    require(not r["actual_share_estimated"] and not r["new_shock"], "Limits")


def verify():
    r = read(audit("mix"))
    verify_info(r)
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--home", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    require(bool(args.home) == bool(args.out), "Both paths")
    r = compute(args.home, args.out) if args.home else verify()
    print(json.dumps({k: r[k] for k in ("designs", "LPs", "flow_runs", "max_gap", "infeasible_at_zero")}))
