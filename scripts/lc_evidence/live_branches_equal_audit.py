"""#381. Enumerate 16**4 leaves, including all collapsed collateral histories."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import live_branches_equal as eq, live_tree_verify as independent
from .record import (check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

P = eq.P
FILES = list(dict.fromkeys([*eq.FILES, *independent.FILES, Path(__file__).resolve()]))


def distance(a, b, n):
    require(len(a) == len(b) and len(a), "Matched levels")
    delta = [x-y for x, y in zip(a, b, strict=True)]
    layers = [float(np.linalg.norm(x)/np.sqrt(len(x))) for x in delta]
    return dict(d=float(np.linalg.norm(layers)), layers=layers,
                root_real=float(abs(delta[0][0, :n]).max()),
                root_positions=float(abs(delta[0][0, n:n+2]).max()),
                peak=max(float(abs(x).max()) for x in delta))


def coupled(indices):
    """Parent map for every chronological history, not just a final twin pair."""
    return (indices[:, None]*8 + np.arange(16)//2).ravel()


def ledger(t, x, z):
    d = eq.path.audit.detail(t, x, z)
    return dict(ledger=float(d["acc"].max()), settlement=float(d["settle"].max()),
                floor=float(d["floor"].min()), slack=float(np.min(d["slack"])),
                active=int(np.any(d["dual"] > 1e-8, axis=1).sum()))


def kernel(t, x, z):
    y = independent.transition(t.m, x, z, t.extra)
    target = .01 + P["lambda"]*(np.array(t.m.primitive[:2])-.01)
    target[0] *= .25
    correction = (target-t.m.p.shock_scales[:2])*t.m.eps[:, :2]
    y[:, :, :2] += correction
    err = float(abs(y[:, 1::2]-t.move(x, z)).max())
    return y, err


def full(t, x, v):
    m = t.m
    require(t.lam == P["lambda"] and t.extra and m.eps.shape == (16, 4)
            and set(map(tuple, m.eps)) == set(product((-1., 1.), repeat=4))
            and np.all(m.prob == 1/16), "Full kernel")
    center = m.center.copy()
    center[14:16] = t.h[:2]
    require(np.array_equal(t.center, center), "Same initial condition")
    states, index = center[None], np.zeros(1, dtype=int)
    trace = []
    for j in range(P["depth"]+1):
        leaf = j == P["depth"]
        n = len(states)
        require(n == 16**j and np.array_equal(np.bincount(index), np.full(8**j, 2**j)),
                "All histories represented")
        if not leaf:
            future = np.empty((n*16, m.ns))
            next_indices = coupled(index)
        width = 1024 if leaf else 64
        summary = dict(n=n, scaled=0., raw=0., dual=0., transition=0., matching=0.,
                       ledger=0., settlement=0., floor=np.inf, slack=np.inf, active=0)
        for start in range(0, n, width):
            end = min(n, start+width)
            sl = slice(start, end)
            a, u = states[sl], v[j][index[sl]]
            b = x[j][index[sl]]
            gap = a-b
            # The other 27 states must coincide. Representative collateral is the largest.
            rep = max(float(gap[:, 3].max()), float(abs(np.delete(gap, 3, axis=1)).max()))
            summary["matching"] = max(summary["matching"], rep)
            z = t.allocation(a, u)
            summary["dual"] = max(summary["dual"], float(abs(eq.path.root.cap.equations(z, t.clock)).max()))
            for k, val in ledger(t, a, z).items():
                if k in ("floor", "slack"):
                    summary[k] = min(summary[k], val)
                elif k == "active":
                    summary[k] += val
                else:
                    summary[k] = max(summary[k], val)
            if leaf:
                normalized = t.residual(a, u)
                raw = t.residual(a, u, scaled=False)
            else:
                links = slice(start*16, end*16)
                y, error = kernel(t, a, z)
                summary["transition"] = max(summary["transition"], error)
                future[links] = y.reshape(-1, m.ns)
                child = t.allocation(future[links], v[j+1][next_indices[links]])
                f = {k: q.reshape(end-start, 16, *q.shape[1:]) for k, q in child.items()}
                normalized = m.conditions(a, z, f, True, m.prob)
                raw = m.conditions(a, z, f, False, m.prob)
            require(np.isfinite(normalized).all() and np.isfinite(raw).all(), "Finite checks")
            summary["scaled"] = max(summary["scaled"], float(abs(normalized).max()))
            summary["raw"] = max(summary["raw"], float(abs(raw).max()))
        summary["passed"] = bool(max(summary["raw"], summary["ledger"]) <= P["raw"] and
                                 max(summary["dual"], summary["scaled"]) <= P["scaled"] and
                                 summary["floor"] > P["minimum_strict"] and
                                 summary["slack"] >= -P["raw"] and
                                 summary["settlement"] <= P["settlement"] and
                                 max(summary["transition"], summary["matching"]) <= P["transition"])
        trace.append(summary)
        if not leaf:
            states, index = future, next_indices
    return trace


def inspect(t, folder, version, side):
    rec = read(folder/"audit.json")
    check_hashes(rec, eq.FILES)
    require(rec["side"] == side and rec["version"] == version and rec["closure"] == t.closure
            and rec["lam"] == P["lambda"] and rec["policy"] == t.artifact, "Scope")
    item = dict(version=version, side=side, closure=t.closure, passed=False,
                iterations=max(0, len(rec["trace"])-1), artifact=rec.get("artifact"))
    if "artifact" not in rec:
        item["failure"] = rec.get("failure", "No archived solution")
        return item, None
    require(digest(folder/"solution.npz") == rec["artifact"], "Artifact")
    with np.load(folder/"solution.npz", allow_pickle=False) as f:
        x = [f["x"+str(i)] for i in range(5)]
        v = [f["v"+str(i)] for i in range(5)]
    t.lam = P["lambda"]
    state_error = max(float(abs(a-b).max()) for a, b in zip(x, t.state(v), strict=True))
    check = t.errors(x, v)
    accounts = eq.path.accounts(t, x, v)
    cap = eq.path.root.levels(t, x, v)
    require(check == rec["residual"] and accounts == rec["accounts"] and cap == rec["active"],
            "Conditional archive")
    data = full(t, x, v)
    item.update(state_error=state_error, limit=check["limit"], data=data,
                passed=bool(rec["passed"] and state_error <= P["transition"] and all(u["passed"] for u in data)))
    return item, v


def compare(first, second, n, across):
    if first is None or second is None:
        return dict(passed=False)
    stat = distance(first, second, n)
    if across:
        passed = (stat["d"] > P["min_branch_distance"] and stat["root_real"] > P["min_root_nonholding"])
    else:
        passed = (stat["d"] < P["replicate_max_distance"] and stat["peak"] < P["replicate_max_entry"])
    return dict(**stat, passed=passed)


def economic_difference(t, first, second):
    """Descriptive root changes. These do not define acceptance or pick a solution."""
    if first is None or second is None:
        return {}
    a, b = [t.allocation(t.center[None], v[0]) for v in (first, second)]
    return {k: float(100*(b[k][0]-a[k][0])/a[k][0]) for k in
            ("spot", "forward", "q", "inv", "down", "ds", "use", "j")}


def audit(run, live, a, b):
    result, details = {}, []
    for closure in P["closure"]:
        t = eq.path.Continuation(run, live/"双标尺A", 5, P["case"], closure)
        trials, controls = [], {}
        for version, base in [("A", a), ("B", b)]:
            for side in ("first", "return"):
                folder = base/closure/side
                try:
                    with np.errstate(all="raise", under="ignore"):
                        r, v = inspect(t, folder, version, side)
                except (ArithmeticError, ValueError, RuntimeWarning, np.linalg.LinAlgError) as ex:
                    r = dict(version=version, side=side, closure=closure, passed=False,
                             failure=type(ex).__name__+" "+str(ex))
                    v = None
                trials.append(r)
                controls[version, side] = v
                details.append(dict(closure=closure, version=version, side=side, passed=r["passed"],
                                    audit=digest(folder/"audit.json"), message=r.get("failure", "")))
                print(closure, version, side, r["passed"], r.get("failure"), flush=True)
        branch = {k: compare(controls[k, "first"], controls[k, "return"], t.n, True) for k in ("A", "B")}
        repeated = {k: compare(controls["A", k], controls["B", k], t.n, False)
                    for k in ("first", "return")}
        economic = {k: economic_difference(t, controls[k, "first"], controls[k, "return"])
                    for k in ("A", "B")}
        ok = all(u["passed"] for u in [*trials, *branch.values(), *repeated.values()])
        result[closure] = dict(trials=trials, separation=branch, reproduction=repeated, passed=ok,
                               first_period_percent=economic, policy=t.artifact)
    return dict(sha256_lf=fingerprints(FILES), section=381, lam=P["lambda"], results=result,
                full_stress=False, estimated=False), {"checks.csv": details}


def main():
    p = argparse.ArgumentParser()
    for k in ("run", "live", "a", "b", "out"):
        p.add_argument("--"+k, required=True, type=Path)
    p.add_argument("--public", action="store_true")
    args = p.parse_args()
    result, files = audit(args.run, args.live, args.a, args.b)
    record = finish(private_directory(args.out), result, files)
    if args.public:
        write_json(eq.OUT, record)
    else:
        require(record == read(eq.OUT), "Replay")
    print({k: v["passed"] for k, v in result["results"].items()})


if __name__ == "__main__":
    main()
