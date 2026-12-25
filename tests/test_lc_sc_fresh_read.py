"""#306. Reopen 360-month tapes. --local HISTORIES MARKET OUT requires all publications.

The raw archives contain the original equation arrays, chosen controls and
realized children, not all child controls. No policy loads or new solves.
"""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace
import unittest

import numpy as np
from scipy.spatial import ConvexHull

from scripts.lc_evidence import sc_fresh_read as rep
from scripts.lc_evidence.record import digest, fingerprints, read, require, rows
from tests import test_lc_sc_solution as previous, test_lc_sc_limits as fleet
from tests import test_lc_sc_market as market


LABELS = ["separate", "line", "ore", "both"]
SEED = 202612250306
N, T = 32, 360
PERIODS = [[0, 120], [120, 240], [240, 360]]
PARTS = {"original": list(range(20, 203, 26)), "extension": list(range(240, 319, 26))}
LEDGER = "case part path start failed22 failed26 route growth utilization".split()+market.market.LABELS
SOURCE = ("policy", "correction", "training")


def tape():
    rng = np.random.Generator(np.random.PCG64(SEED))
    x = np.empty((N, T), dtype=np.int64)
    x[:, 0] = np.arange(N) % 16
    for i in range(N):
        x[i, 1:] = rng.integers(0, 16, T-1)
    return x


def design():
    p = read(rep.fresh.DOC)
    require(p == rep.PLAN and p["seed"] == SEED and p["cases"] == LABELS
            and (p["paths"], p["months"], p["raw"], p["cash"]) == (N, T, 1.e-8, 1.e-12)
            and p["periods"] == PERIODS and p["starts"] == sum(PARTS.values(), []), "Registered protocol")
    seq = tape()
    require(sha256(seq.astype("u1").tobytes()).hexdigest() ==
            "3cc759ffd47a6fe2669641825fb1f2b46bed20bcbc79dfc77343c05c0a8ce24f", "Seed or path order")
    for label in LABELS:
        e = rep.fresh.driver(label)
        require(e.PLAN["chunk"] == 12 and e.PLAN["labels"] == [label]
                and e.PLAN["factors"] == [4] and e.PLAN["alternatives"] == {label: 0.}
                and e.DESIGNS == {"extended": [N, T, SEED]}, "One frozen rule per tape")
        np.testing.assert_array_equal(e.tape("extended"), seq)


def previous_case(label):
    catalog = read(rep.sr.OUT if label == "separate" else rep.sol.OUT)
    h, = [r for r in catalog["paths"] if r["label"] == label and r["design"] == "long"]
    pos = previous.HEDGE if label == "separate" else next(
        c["holdings"] for c in catalog["cases"] if c["case"] == label)
    return h, pos


def public():
    for f in (rep.sr.OUT, rep.sol.OUT, rep.sm.OUT, rep.scale.OUT, rep.OUT):
        require(f.is_file(), "Pending publication: "+f.name)
    design()
    v = rep.validate(read(rep.OUT))
    require(len({c["archive"] for c in v["cases"]}) == len(LABELS), "Independent archives")
    expected = {"windows.csv"}
    for h in v["cases"]:
        ref, _ = previous_case(h["label"])
        require(h["rule"] == h["design"] == "extended" and h["s"] == 4 and h["ratio"] is None
                and h["archive"] != ref["archive"] and h["link"] == 0.
                and all(h[k] == ref[k] for k in (*SOURCE, "k", "h"))
                and 0. <= h["balance"] < 1.e-12 and 0 <= h["plan_check"] <= h["peak"]
                and 0 <= h["settlement"] <= h["peak"] and 0 <= h["complete"] <= h["through60"] <= N,
                "All original policy identities, raw thresholds and periods")
        if h["failures"]:
            expected.add("failures.csv")
            block = next(d for d in h["blocks"] if d["failures"])
            require(block["start"] <= h["first"] < block["stop"]
                    and all(k and type(n) is int and n > 0 for k, n in h["reasons"].items()),
                    "Earliest failure and all reasons")
        require((h["through60"] == N) == (h["first"] is None or h["first"] >= 60), "Initial 60 months")
        left = N
        for period in h["blocks"]:
            require(max(0, left+period["complete"]-N) <= period["cumulative"] <= min(left, period["complete"])
                    and 0 <= period["settlement"] <= period["peak"], "Cumulative path intersection")
            left = period["cumulative"]
        for result, name in zip(h["data"], PARTS, strict=True):
            require(result["part"] == name and list(result["market"]) == market.VIEWS, "All views")
            n = N*len(PARTS[name])
            flags = {r["bad"] for r in result["market"].values()}
            longer = {r["flagged"] for r in result["fleet"].values()}
            require(len(flags) == len(longer) == 1 and 0 <= min(flags) <= min(longer) <= h["failures"],
                    "22 and 26-level windows retain failures")
            for r in result["market"].values():
                require(r["n"] == n and len(r["singles"]) == len(r["median"]) == 11
                        and max(r["singles"]) <= n and min(r["singles"]) >= 0
                        and r["hull"]-r["bad_hull"] <= n-r["bad"] and min(r["median"][7:]) > 0.,
                        "Four-coordinate support")
            for r in result["fleet"].values():
                lo, m, hi = map(np.asarray, (r["minimum"], r["median"], r["maximum"]))
                require(r["n"] == n and lo.shape == m.shape == hi.shape == (6,)
                        and np.all((lo > 0) & (lo <= m) & (m <= hi))
                        and 0 <= r["capacity_hits"] <= n and 0 <= r["load_hits"] <= n, "Scale summary")
            for field in ("minimum", "median", "maximum"):
                fleet.close(result["fleet"]["primary"][field][1], result["fleet"]["sc"][field][1])
                fleet.close(result["fleet"]["primary"][field][-1], 1.)
    require(set(v["local_sha256"]) == expected, "Failure ledger availability")
    return v


def blocks(data):
    """Time first. Each cumulative count carries failures across both boundaries."""
    failed = (data["peak"] > 1.e-8) | (data["floor"] <= 0.) | (data["settlement"] > 1.e-12)
    require(failed.shape == (T, N), "All 32 histories")
    np.testing.assert_array_equal(~failed, data["passed"])
    out = []
    for a, b in PERIODS:
        f = failed[a:b]
        out.append(dict(start=a, stop=b, complete=int((f.sum(0) == 0).sum()),
                        cumulative=int((failed[:b].sum(0) == 0).sum()), failures=int(f.sum()),
                        peak=float(data["peak"][a:b].max()), floor=float(data["floor"][a:b].min()),
                        settlement=float(data["settlement"][a:b].max())))
    return out


def archive(root, label, model, identity, positions, signature):
    # Isolate the longer seed specification in the pre-existing independent
    # NPZ reader and transition checks. The former groups are never mutated.
    draws = {"extended": (N, T, SEED)}
    tr = previous.joint.transitions
    transitions = FunctionType(tr.__code__, dict(tr.__globals__, DRAWS=draws))
    check = SimpleNamespace(DRAWS=draws, verify_raw=previous.joint.verify_raw, transitions=transitions)
    source = previous.history
    read_blocks = FunctionType(source.__code__, dict(source.__globals__, joint=check))
    rec, data, failed = read_blocks(root/label/"extended", label, "extended", model, identity,
                                    positions, rep.fresh.driver(label).PLAN, signature)
    np.testing.assert_array_equal(data["sign"], tape().T)
    rec["rule"] = "extended"
    for f in failed:
        f["rule"] = "extended"
    rec["blocks"] = blocks(data)
    rec["reasons"] = dict(Counter(f["binding"] for f in failed))
    return rec, data, failed


def packed(data, starts):
    """Read the actual route controls, not the recovered allocation of sc_targets."""
    def take(name):
        x = data[name]
        return np.concatenate([x[t:t+26].swapaxes(0, 1) for t in starts])
    x = take("state")
    total, sc = take("q"), take("q_sc")
    k = x[..., 6]+.45*x[..., 9]+.8*x[..., 10]
    active = .40*take("a_sc")
    combined = active+.35*take("a_mica")+.25*take("a_salt")
    p, f = take("spot"), take("forward")
    inv = (take("physical")+take("inv"))*.5
    passing = take("passed")
    bad, longer = ~passing[:, :22].all(1), ~passing.all(1)
    moments, scales = {}, {}
    for name, q, a in (("primary", total, combined), ("sc", sc, active)):
        for view, y in (("monthly", q), ("load", q/k)):
            m = np.stack((p, y, inv, f), axis=-1)
            moments[name+"_"+view] = market.model_moments(m[:, :22])
        moments[name+"_daily"] = moments[name+"_monthly"]
        def levels(index):
            return [v[:, index].sum(1) for v in (q, k, a, total)]
        q0, k0, a0, t0 = levels(fleet.SLOTS[0])
        q1, k1, a1, t1 = levels(fleet.SLOTS[1])
        v = np.column_stack((q1/q0, k1/k0, (q1/k1)/(q0/k0), (a1/k1)/(a0/k0),
                             (q1/a1)/(q0/a0), (q1/t1)/(q0/t0)))
        fleet.close(v[:, 0], v[:, 1]*v[:, 3]*v[:, 4])
        scales[name] = v
    return moments, bad, scales, longer


def comparison(grid, values, bad):
    """Use half-spaces of the historical convex hull, not the LP routine."""
    g = grid.reshape(644, 11)
    hit = (values >= g.min(0)) & (values <= g.max(0))
    box = np.flatnonzero(hit[:, :4].sum(1) == 4)
    inside = np.zeros(len(bad), dtype=bool)
    if len(box):
        points = g[:, :4]
        planes = ConvexHull(points).equations
        x = values[box, :4]
        gaps = x@planes[:, :4].T+planes[:, 4]
        gap = (gaps/abs(planes[:, :4]).sum(1)).max(1)
        inside[box] = gap <= 0.
        # A small positive facet bound alone cannot prove membership of a
        # max-norm neighbourhood. Check that polytope explicitly if needed.
        near = box[(gap > 0.) & (gap <= market.EPS)]
        if len(near):
            corners = np.array(list(product((-1., 1.), repeat=4)))*market.EPS
            body = (points[:, None]+corners[None]).reshape(-1, 4)
            planes = ConvexHull(body).equations
            inside[near] = (values[near, :4]@planes[:, :4].T+planes[:, 4] <= 1.e-13).all(1)
    return dict(n=len(bad), bad=int(bad.sum()), box=len(box), hull=int(inside.sum()),
                bad_hull=int(bad[inside].sum()), singles=hit.sum(0).tolist(),
                volume=int((hit[:, 7:].sum(1) == 4).sum()), median=np.median(values, axis=0))


def compare(measured, saved):
    require(set(measured) == set(saved), "Every summary column")
    for k, x in measured.items():
        if isinstance(x, (list, int)):
            require(x == saved[k], k)
        else:
            market.near(x, saved[k])


def local(root, targets, out):
    v = public()
    require(read(out/"audit.json") == v, "Published replay")
    evidence = read(rep.sm.OUT)
    limits = read(rep.scale.OUT)["observed"]
    windows = rows(out/"windows.csv", v["local_sha256"]["windows.csv"])
    require(len(windows) == 3072 and list(windows[0]) == LEDGER, "Every 22/26 window and both quantities")
    offset, failures = 0, []
    signature = fingerprints(rep.fresh.FILES)
    for label, h in zip(LABELS, v["cases"], strict=True):
        ref, positions = previous_case(label)
        if label == "separate":
            model, group = previous.ss.ja.Joint(dict(s=4, label=label)), "expanded"
        else:
            model, group = previous.ss.Supply(previous.spec(label)), "supply"
        rec, raw, flags = archive(root, label, model, tuple(ref[k] for k in SOURCE), positions, signature)
        require(rec == {k: value for k, value in h.items() if k != "data"}, "Every history and raw peak")
        failures += flags
        folder = targets/group/label
        path = folder/"windows.npz"
        meta = read(folder/"summary.json")
        sha = digest(path)
        require(sha == meta["sha"] and [r["source"] for r in evidence["results"]
                if (r["group"], r["label"]) == (group, label)] == [sha]*6, "Same historical targets")
        with np.load(path, allow_pickle=False) as market_data:
            for item in h["data"]:
                starts = PARTS[item["part"]]
                x, bad, y, longer = packed(raw, starts)
                for name in market.VIEWS:
                    compare(comparison(market_data[name], x[name], bad), item["market"][name])
                for k in fleet.KINDS:
                    compare(fleet.stats(y[k], longer, limits[k]), item["fleet"][k])
                for i in range(len(bad)):
                    for k in fleet.KINDS:
                        row = windows[offset]
                        offset += 1
                        expected = [label, item["part"], str(i % N), str(starts[i//N]),
                                    str(bad[i]), str(longer[i]), k]
                        require([row[c] for c in LEDGER[:7]] == expected, "Segment, sign and address")
                        market.near([float(row[c]) for c in LEDGER[7:]],
                                    [y[k][i, 0], y[k][i, 2], *x[k+"_monthly"][i]])
    require(offset == len(windows), "Window ledger exhausted")
    if failures:
        tab = rows(out/"failures.csv", v["local_sha256"]["failures.csv"])
        require(tab == [{k: str(value) for k, value in r.items()} for r in failures], "No excluded failures")
    print("Verified 46,080 dates, the two continuation boundaries, 1,536 windows and 3,072 route records")


class Fresh(unittest.TestCase):
    def test_protocol(self):
        design()

    def test_publication(self):
        public()

    def test_no_restart(self):
        z = dict(peak=np.full((T, N), 1.e-8), settlement=np.full((T, N), 1.e-12),
                 floor=np.ones((T, N)), passed=np.ones((T, N), dtype=bool))
        z["peak"][119, 0] += 1.e-13
        z["settlement"][120, 1] += 1.e-15
        z["floor"][240, 0] = 0.
        z["passed"][[119, 120, 240], [0, 1, 0]] = False
        expected = blocks(z)
        self.assertEqual([v["complete"] for v in expected], [31]*3)
        self.assertEqual([v["cumulative"] for v in expected], [31, 30, 30])
        self.assertEqual(rep.numerical({k: x.T for k, x in z.items()}), expected)

    def test_windows(self):
        rng = np.random.default_rng(306)
        d = {k: np.exp(.1*rng.normal(size=(T, N))) for k in
             "q q_sc a_sc a_mica a_salt spot forward inv physical".split()}
        d["state"] = np.ones((T, N, 27))
        d["passed"] = np.ones((T, N), dtype=bool)
        d["passed"][[239, 261, 262, 343, 344], [0, 1, 2, 3, 4]] = False
        self.assertFalse(packed(d, PARTS["original"])[3].any())
        values, bad, growth, scale = packed(d, PARTS["extension"])
        self.assertEqual(np.flatnonzero(bad).tolist(), [1])
        self.assertEqual(np.flatnonzero(scale).tolist(), [1, 2, 99])
        self.assertEqual(values["primary_monthly"].shape, (128, 11))
        self.assertEqual(growth["sc"].shape, (128, 6))

    def test_four_not_eleven(self):
        grid = np.zeros((28, 23, 11))
        grid.reshape(-1, 11)[:4, :4] = np.eye(4)
        grid[:, :, 7:] = 2.
        x = np.ones((3, 11))
        x[0, :4] = .25
        x[1, :4] = .4
        x[2, :4] = -1.
        r = comparison(grid, x, np.array([True, False, False]))
        self.assertEqual((r["box"], r["hull"], r["bad_hull"], r["volume"]), (2, 1, 1, 0))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--local"]:
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
