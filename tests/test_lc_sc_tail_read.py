"""#310. One synthetic wealth extension per ore case. No policy loads or refits.

--local SUPPLY SOURCE OUT audits the inherited-state residual ledgers and
the three separate dynamic histories. The inherited blocks save raw residuals
only. Their state identity is pinned by the source hash and the first date
also has an independent match to the new dynamic archive.
"""
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import sc_tail_read as rep
from scripts.lc_evidence.record import check_hashes, digest, fingerprints, read, require, rows
from tests import test_lc_sc_solution as old


CASES = ["ore", "both"]
DESIGNS = {"first": [16, 120, 202612250001], "long": [32, 240, 202612250002],
           "independent": [16, 240, 202612250310]}
YEARS = [5, 6, 7, 8]
BOND = "E35.bond_euler_WID[1]"
RAW, CASH = 1.e-8, 1.e-12
near = old.near


def protocol():
    p = rep.PLAN
    require(p == read(rep.t.DOC) and p["times"] == [12*k-1 for k in YEARS] and p["months"] == 360
            and p["labels"] == CASES and rep.t.DESIGNS == DESIGNS and (p["raw"], p["cash"]) == (RAW, CASH)
            and rep.rule.fp.PLAN["seed"] == 202612235171 and rep.sol.PLAN["observables"] == old.FIELDS,
            "Registered cases and controls")
    for driver, files in ((rep.t.driver, rep.t.FILES), (rep.pair.driver, rep.pair.FILES)):
        e = driver()
        require(e.PLAN["designs"] == DESIGNS and e.PLAN["training"] == p and e.FILES == files
                and e.PLAN["settlement"] == CASH and e.PLAN["limit"] == RAW
                and e.PLAN["factors"] == [4] and e.ja.LABELS == {"ore": 0., "both": 0.},
                "Only the projection changes")
        for d, (n, T, seed) in DESIGNS.items():
            rng = np.random.Generator(np.random.PCG64(seed))
            tape = np.column_stack((np.arange(n) % 16, rng.integers(0, 16, (n, T-1))))
            np.testing.assert_array_equal(e.tape(d), tape)
            for l in CASES:
                require(e.location(Path("a"), 4, l, d) == Path("a/histories")/l/d, "Fresh histories")


def public():
    protocol()
    require(rep.sol.OUT.is_file() and rep.OUT.is_file(), "Both #294 and #310 certificates are required")
    original = old.public()
    v = rep.validate(read(rep.OUT))
    files, seen = set(), set()
    for case in v["cases"]:
        l = case["label"]
        source, = [c for c in original["cases"] if c["case"] == l]
        require((source["orders"][-1], source["correction"], source["training"]) ==
                (case["policy"], case["previous"], case["prior"]) and case["sample"] != case["prior"]
                and case["previous"] != case["correction"] and 0 < case["metrics"]["rank"] <= 442
                and np.isfinite(list(case["metrics"].values())).all(), "Original policy and new fit")
        for r in case["inherited"]:
            src, = [h for h in original["paths"] if (h["label"], h["design"]) == (l, r["design"])]
            require(src["peak"] == r["old_peak"] and r["after"] >= r["lost"]
                    and r["old_peak"] >= 0 and r["peak"] >= 0, "Matched inherited failures")
            for key, field, peak in (("before", "before_equations", "old_peak"),
                                     ("after", "after_equations", "peak")):
                names = r[field]
                require(names == sorted(set(names)) and bool(names) == (r[peak] > RAW)
                        and (not names or r[key] > 0), "Equation failures separate from slack failures")
            if r["before"] or r["after"]:
                files.add("regression.csv")
        for h in case["dynamic"]:
            n, T, _ = DESIGNS[h["design"]]
            require(h["rule"] == "tail" and h["label"] == l and h["ratio"] is None and h["s"] == 4
                    and h["link"] == 0. and h["k"] > 0 and 0 <= h["balance"] < 1.e-12
                    and 0 <= h["unpaired_check"] < 1.e-12 and 0 <= h["settlement"] <= h["peak"]
                    and 0 <= h["plan_check"] <= h["peak"] and h["complete"] <= h["through60"] <= n
                    and (h["through60"] == n) == (h["first"] is None or h["first"] >= 60)
                    and (h["first"] is None or 0 <= h["first"] < T), "Dynamic limits and timing")
            near(h["h"], 4*old.P/old.Q)
            if h["failures"]:
                files.add("failures.csv")
            if h["design"] == "independent":
                require("relative_level_difference" not in h, "Independent tape has no matched reference")
            else:
                x = h["relative_level_difference"]
                require(list(x) == old.FIELDS and min(x.values()) >= 0. and np.isfinite(list(x.values())).all(),
                        "Paired levels only")
            seen.add(h["archive"])
    require(len(seen) == 6 and files == set(v["local_sha256"]), "Six fresh archives and both event ledgers")
    return v


def additions(states, anchor):
    # Month t consumes t prior transitions when indexed from zero.
    add = []
    for year in YEARS:
        t = year*12-1
        point = states[64*t:64*(t+1)]
        for factor in (np.sqrt(30./year), -np.sqrt(30./year)):
            y = point.copy()
            for k in (11, 12, 13):
                y[:, k] = anchor[k]+(point[:, k]-anchor[k])*factor
            add.append(y)
    return np.concatenate(add)


def training(supply, source, label):
    parent = supply/"rules"/label
    folder = source/"rules"/label
    with np.load(supply/"series"/label/"order2.npz", allow_pickle=False) as z:
        anchor, width = z["base"], z["widths"]
    initial = read(parent/"metadata.json")
    old.training(supply, label, anchor, width, initial["policy"])
    c = read(folder/"metadata.json")
    check_hashes(c, rep.t.FILES)
    require(c["label"] == label and c["s"] == 4 and c["plan"] == rep.PLAN
            and c["previous"] == initial["correction"] and c["prior"] == initial["sample"]
            and c["ratio"] == initial["ratio"] and c["policy"] == initial["policy"]
            and c["sample"] == digest(folder/"training.npz") and c["correction"] == digest(folder/"rule.npz"),
            "Same R6 and same original rows")
    with np.load(parent/"rule.npz", allow_pickle=False) as a, np.load(folder/"rule.npz", allow_pickle=False) as b:
        np.testing.assert_array_equal(a["proj"], b["proj"])
        P, beta = b["proj"], b["beta"]
        require(beta.shape == (442, 24) and np.isfinite(beta).all() and not np.array_equal(a["beta"], beta),
                "A distinct projection on the same directions")
    with np.load(parent/"training.npz", allow_pickle=False) as a, np.load(folder/"training.npz", allow_pickle=False) as b:
        z = dict(b)
        orig = a["states"]
        x = additions(orig, anchor)
        np.testing.assert_array_equal(x, z["added"])
        require(np.unique(np.vstack((orig[512:], a["added"], x)), axis=0).shape == (6656, 27),
                "Distinct original and reflected synthetic rows")
        for k, shape in (("now", (6656, 23)), ("after", (6656, 8, 23)), ("errors", (6656, 26))):
            require(z[k].shape == shape and np.isfinite(z[k]).all(), k)
            np.testing.assert_array_equal(z[k][:6144], a[k])
    u, v = z["now"][6144:], z["after"][6144:]
    coord = (x-anchor)/width
    K = x[:, 6]+.45*x[:, 9]+.8*x[:, 10]
    k0 = anchor[6]+.45*anchor[9]+.8*anchor[10]
    coord[:, 6] = k0*(1.-k0/K)/width[6]
    keep = np.setdiff1d(np.arange(23), [11, 12])
    near(u[:, keep], coord[:, old.KEEP[keep]], 1.e-12)
    # Both settled claims use one common spot. Eliminate it without a stored price.
    value = u[:, 11:13]*width[12:14]-(x[:, 12:14]-anchor[12:14])
    value += x[:, 16:17]*x[:, 14:16]-anchor[16]*anchor[14:16]
    holdings = x[:, 14:16]-anchor[14:16]
    near(value[:, 0]*holdings[:, 1], value[:, 1]*holdings[:, 0], 1.e-12)
    # The projected control map drops only the fourth sign. Check all eight continuations.
    noise = np.array(list(product((-1., 1.), repeat=3)))*[.0025, .01, .01]
    nxt = x[:, :3]*[.8, .75, .7]
    nxt[:, 0] += 2*(x[:, 0]-x[:, 23])+x[:, 24]
    near(v[:, :, :3]*width[:3]+anchor[:3], nxt[:, None]+noise, 1.e-12)
    err = z["errors"][:, np.r_[0:11, 13:26]]
    design = old.aug.features(z["now"]@P)
    metrics = c["metrics"]
    near([metrics[k] for k in ("before", "rms_in", "estimated_step")],
         [abs(err).max(), np.sqrt(np.mean(err**2)), abs(design@beta).max()], 1.e-14)
    design /= np.linalg.norm(design, axis=0)
    ev = np.linalg.eigvalsh(design.T@design)
    kept = np.sqrt(ev[ev > 1.e-10*ev[-1]])
    near([metrics["rank"], metrics["smallest"], metrics["largest"]], [len(kept), kept[0], kept[-1]], 2.e-9)
    return c


def replay(folder, label, d, model, ident, holdings):
    # Reuse #294's independent six-cell, inventory, bond, budget, transition
    # and raw-equation audits. Supply a private map, without altering #294.
    tr = old.joint.transitions
    link = FunctionType(tr.__code__, dict(tr.__globals__, DRAWS=DESIGNS))
    checks = SimpleNamespace(verify_raw=old.joint.verify_raw, transitions=link, DRAWS=DESIGNS)
    fn = FunctionType(old.history.__code__, dict(old.history.__globals__, joint=checks))
    h, data, bad = fn(folder, label, d, model, ident, holdings, rep.pair.driver().PLAN,
                      fingerprints(rep.pair.FILES))
    for r in [h, *bad]:
        r["rule"] = "tail"
    return h, data, bad


def raw(file, n):
    with np.load(file, allow_pickle=False) as z:
        labels = z["labels"].tolist()
        require(sha256("\n".join(labels).encode()).hexdigest() == old.joint.RAW_SHA, "560 original rows")
        x = abs(z["raw"])
        floor, cash = z["floor"], z["settlement"]
        require(x.shape == (12, n, 560) and np.isfinite(x).all() and np.isfinite([floor, cash]).all(),
                "Every inherited node")
        peak = x.max(2)
        np.testing.assert_array_equal(peak, z["peak"])
        np.testing.assert_array_equal(x[:, :, labels.index("settlement")], abs(cash))
        ok = (x <= RAW).all(2) & (cash <= CASH) & (floor > 0.)
        if "passed" in z:
            np.testing.assert_array_equal(ok, z["passed"])
        names = {labels[k] for k in np.flatnonzero((x > RAW).any((0, 1)))}
        return ok, peak, x[:, :, labels.index(BOND)], names


def inherited(supply, source, c, design, parent):
    l, d = c["label"], design["design"]
    n, T, _ = DESIGNS[d]
    folder = supply/"histories"/l/d
    before = read(folder/"audit.json")
    require(digest(folder/"audit.json") == parent["archive"], "Exact #294 input")
    tables, sides = [], [[], []]
    for t, block, expected in zip(range(0, T, 12), before["blocks"], design["blocks"], strict=True):
        a = folder/f"t{t}.npz"
        b = source/"common"/l/d/a.name
        require(digest(a) == block["sha"] and block["time"] == t and digest(b) == expected
                and read(b.with_suffix(".json")) == dict(start=t, file=expected, archive=parent["archive"],
                                                        correction=c["correction"]), "Inherited block linkage")
        if not t:
            # At t=0 only, inherited and new policy paths must be on identical states.
            with np.load(b, allow_pickle=False) as u, np.load(source/"histories"/l/d/a.name,
                                                             allow_pickle=False) as v:
                for k in ("raw", "settlement", "floor", "peak"):
                    near(u[k][0], v[k][0], 1.e-12)
        for side, file in zip(sides, (a, b), strict=True):
            side.append(raw(file, n))
    for side, key, peak in zip(sides, ("before", "after"), ("old_peak", "peak"), strict=True):
        require(sorted(set.union(*(b[3] for b in side))) == design[key+"_equations"]
                and max(b[1].max() for b in side) == design[peak], "All missed equations")
    (u, p, f), (v, q, g) = [[np.vstack([b[k] for b in side]) for k in range(3)] for side in sides]
    changes = np.bincount((2*u+v).ravel(), minlength=4)
    require((design["before"], design["after"], design["gained"], design["lost"]) ==
            (changes[0]+changes[1], changes[0]+changes[2], changes[1], changes[2]), "Same-state confusion table")
    for i, j in np.argwhere(~(u & v)):
        tables.append(dict(case=l, design=d, path=int(j), month=int(i), old_peak=p[i, j], new_peak=q[i, j],
                           old_ok=u[i, j], new_ok=v[i, j], old_bond=f[i, j], new_bond=g[i, j]))
    return tables


def local(supply, source, out):
    v = public()
    require(v == read(out/"audit.json"), "Private and portable summaries")
    baseline = read(rep.sol.OUT)
    table, failure = [], []
    for c in v["cases"]:
        l = c["label"]
        original, = [z for z in baseline["cases"] if z["case"] == l]
        holdings = original["holdings"]
        meta = training(supply, source, l)
        require(all(meta[k] == c[k] for k in ("prior", "previous", "metrics", "policy", "correction", "sample")),
                "Correct replacement")
        model = old.ss.Supply(old.spec(l))
        old.settings(model, *old.TECH[l])
        for h in c["dynamic"]:
            d = h["design"]
            ident = c["policy"], c["correction"], c["sample"]
            rebuilt, data, bad = replay(source/"histories"/l/d, l, d, model, ident, holdings)
            require(rebuilt == {k: h[k] for k in rebuilt}, "Dynamic paths, counts, timings and raw peaks")
            failure.extend(bad)
            if d == "independent":
                continue
            prev, = [r for r in baseline["paths"] if r["label"] == l and r["design"] == d]
            prior, z, _ = old.history(supply/"histories"/l/d, l, d, model,
                                      (c["policy"], c["previous"], c["prior"]), holdings,
                                      rep.rule.driver().PLAN, fingerprints(rep.rule.FILES))
            require(prior == {k: prev[k] for k in prior}, "Original failures stay in #294")
            np.testing.assert_array_equal(z["sign"], data["sign"])
            np.testing.assert_array_equal(z["state"][0], data["state"][0])
            for k in old.FIELDS:
                require(z[k].min() > 0 and data[k].min() > 0, "Positive relative denominators")
                near(h["relative_level_difference"][k], (abs(data[k]-z[k])/z[k]).max(), 1.e-13)
            item, = [r for r in c["inherited"] if r["design"] == d]
            table.extend(inherited(supply, source, c, item, prev))
    for name, expected in (("regression.csv", table), ("failures.csv", failure)):
        file = out/name
        if expected:
            observed = rows(file, v["local_sha256"][name])
            require(observed == [{k: str(x) for k, x in r.items()} for r in expected],
                    "All inherited and dynamic failures separately retained")
        else:
            require(not file.exists(), "No unreported failure ledger")
    print("Verified 2 x 6656 training inputs, 19200 inherited and 26880 dynamic nodes.",
          "Inherited union:", len(table), "dynamic failures:", len(failure))


class Tail(unittest.TestCase):
    def test_registered_wealth(self):
        protocol()
        rng = np.random.default_rng(310)
        x, a = rng.normal(size=(6144, 27)), rng.normal(size=27)
        before = x.copy()
        out = rep.t.spread(x, a)
        np.testing.assert_array_equal(out, additions(before, a))
        np.testing.assert_array_equal(x, before)
        for n, y in enumerate(YEARS):
            positive, negative = np.split(out[128*n:128*(n+1)], 2)
            near(.5*(positive[:, 11:14]+negative[:, 11:14]), np.tile(a[11:14], (64, 1)))

    def test_exact_pairs_only(self):
        calls = []
        def evaluate(x, only_price=False):
            calls.append((len(x), only_price))
            return x[:, 4:5].copy() if only_price else x.copy()
        f = rep.pair.memoize(SimpleNamespace(evaluate=evaluate))
        z = np.arange(1., 73.).reshape(3, 24).repeat(2, axis=0)
        for flag in (True, False):
            for data, size in [(z, 3), (z[:5], 5), (z[[0, 2, 1, 3]], 4)]:
                np.testing.assert_array_equal(f.evaluate(data, flag), data[:, 4:5] if flag else data)
                self.assertEqual(calls[-1], (size, flag))
            for col in range(24):
                changed = z.copy()
                changed[-1, col] = np.nextafter(z[-1, col], np.inf)
                np.testing.assert_array_equal(f.evaluate(changed, flag),
                                              changed[:, 4:5] if flag else changed)
                self.assertEqual(calls[-1], (6, flag))

    def test_flags(self):
        residuals = np.zeros((1, 5, 2))
        residuals[0, 0, 0] = RAW
        residuals[0, 1, 1] = np.nextafter(RAW, np.inf)
        cash = np.full((1, 5), CASH)
        cash[0, 2] = np.nextafter(CASH, np.inf)
        with BytesIO() as f:
            np.savez(f, labels=[BOND, "market"], raw=residuals, peak=abs(residuals).max(-1),
                     floor=[[1., 1., 1., 0., -1.]], settlement=cash)
            f.seek(0)
            good, peak, bond, names = rep.audit(f)
        np.testing.assert_array_equal(good, [[True, False, False, False, False]])
        self.assertEqual(names, ["market"])
        self.assertEqual(peak[0, 0], bond[0, 0])

    def test_certificate(self):
        public()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--local"]:
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
