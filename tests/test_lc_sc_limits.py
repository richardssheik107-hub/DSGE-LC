"""#301. Independent aligned totals and production, capacity, hours and mix bounds.

--local NIGHT EXPANDED SUPPLY MARKET OUT verifies the two market inputs, all
24 histories, and all 8,448 ledger rows. No training or policy evaluation.
"""
from calendar import monthrange
from itertools import product
from pathlib import Path
import math
import sys
import unittest

import numpy as np

from scripts.lc_evidence import sc_limits as sl
from scripts.lc_evidence.record import VERIFY, digest, fingerprints, mapped, months, read, require, rows
from tests import test_lc_sc_market as origin


KINDS = ("primary", "sc")
COLS = "production fleet per_fleet hours_per_fleet per_hour mix".split()
DATES = months("2024-05", "2026-06")
OLD, NEW = months("2024-08", "2025-05"), months("2025-08", "2026-05")
SLOTS = [[DATES.index(t) for t in span] for span in (OLD, NEW)]
COUNTS = ("n", "flagged", "capacity_hits", "load_hits")


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1.e-12, rtol=0., equal_nan=False)


def aggregate(tab, total):
    for k in KINDS:
        part = [r for r in tab if r["route"] == k]
        top = total[k]
        require(all(top[s] == sum(z[s] for z in part) for s in COUNTS)
                and len(part) == 12 and top["n"] == 4224, "Twelve matched candidates")
        # These are six possibly different maxima. Only load drives the optimistic bound.
        close(top["maximum"], [max(r["maximum"][i] for r in part) for i in range(6)])
        best = max(part, key=lambda r: r["generous"])
        require(top["best"] == [best["group"], best["label"]], "Winner and tie order")
        close(top["generous"], best["generous"])
        close(top["missing"], min(r["missing"] for r in part))


def public():
    for name in (sl.sm.OUT, sl.t.growth.OUT, sl.OUT):
        require(name.is_file(), "Missing upstream or #301 certificate: "+name.name)
    upstream = sl.sm.validate(read(sl.sm.OUT))
    v = sl.validate(read(sl.OUT))
    plan = v["plan"]
    require(plan["width"] == "_wide" and plan["start"] == DATES[0] and plan["order"] == list(KINDS)
            and [list(range(*plan[k])) for k in ("early", "late")] == SLOTS
            and plan["quantities"] == COLS and set(v["local_sha256"]) == {"scales.csv"}
            and set(v["observed"]) == set(v["all"]) == set(KINDS), "Two ten-month bins")
    require([(r["group"], r["label"], r["route"]) for r in v["cases"]] ==
            [(g, l, k) for g, l in origin.CASES for k in KINDS], "No filtered paths or technology")
    prior = read(sl.t.growth.OUT)["cases"]
    for k in KINDS:
        y = v["observed"][k]
        target, = [r["growth"] for r in prior if r["route"] == k and r["sensitivity"] == "_wide"
                   and r["span"] == "all"]
        require(y == target and y["days"] == 1. and y["q"] > 0.
                and all(0. < y[n][0] <= y[n][1] <= y[n][2] for n in ("capacity", "use")),
                "Survey endpoints")
        close(y["daily"], y["capacity"])
        close(np.multiply(y["use"], y["capacity"][::-1]), np.full(3, y["q"]))
    for i, pair in enumerate(origin.CASES):
        p, s = v["cases"][2*i:2*i+2]
        flags = {r["bad"] for r in upstream["results"] if (r["group"], r["label"]) == pair}
        require(len(flags) == 1 and next(iter(flags)) <= p["flagged"] == s["flagged"]
                and p["accounting_error"] == s["accounting_error"], "All 26 levels, including last four")
        for name in ("minimum", "maximum", "median"):
            close(p[name][1], s[name][1])
            close(p[name][5], 1.)
        for r in (p, s):
            y = v["observed"][r["route"]]
            a, b = (np.array(r[j]) for j in ("minimum", "maximum"))
            require(a.shape == b.shape == (6,) and np.isfinite([a, b, r["median"]]).all()
                    and 0. <= r["accounting_error"] < 1.e-12 and r["n"] == 352
                    and a[1]*a[2] <= a[0]+1.e-12 and b[1]*b[2] >= b[0]-1.e-12
                    and a[3]*a[4] <= a[2]+1.e-12 and b[3]*b[4] >= b[2]-1.e-12,
                    "Positive levels and compatible extrema")
            for j, (limit, count) in enumerate((("capacity", "capacity_hits"), ("use", "load_hits")), 1):
                lo, _, hi = y[limit]
                if b[j] < lo or a[j] > hi:
                    require(r[count] == 0, "Disjoint intervals")
                if a[j] >= lo and b[j] <= hi:
                    require(r[count] == r["n"], "Contained intervals")
            close(r["generous"], y["capacity"][2]*b[2])
            close(r["missing"], y["use"][0]/b[2]-1.)
    aggregate(v["cases"], v["all"])
    return v


def real(day):
    """Reconstruct the target from #291 and #292 levels, independently of #295.slow."""
    feed = VERIFY/"lc_evidence_sc_feed_20261225.json"
    supply = mapped(rows(day/"精矿A/核验B/monthly.csv", read(feed)["local_sha256"]["monthly.csv"]), "month")
    caps = mapped(rows(day/"同源口径A/核验/monthly.csv",
                       read(sl.t.growth.CAP)["local_sha256"]["monthly.csv"]), "month")

    def sums(value):
        return [math.fsum(value(t) for t in dates) for dates in (OLD, NEW)]

    old, new = sums(lambda t: monthrange(*map(int, t.split("-")))[1])
    require(new == old and len(OLD) == len(NEW) == 10, "Matched calendar")
    answer = {}
    for kind, cells in (("primary", ["sc_t", "mica_t", "salt_t"]), ("sc", ["sc_t"])):
        q0, q1 = sums(lambda t: sum(float(supply[t][k]) for k in cells))
        lo = sums(lambda t: float(caps[t][kind+"_low_wide"]))
        hi = sums(lambda t: float(caps[t][kind+"_high_wide"]))
        mid = sums(lambda t: float(caps[t]["primary"])) if kind == "primary" else [
            (a+b)*.5 for a, b in zip(lo, hi, strict=True)]
        pairs = [(hi[0], lo[1]), (mid[0], mid[1]), (lo[0], hi[1])]
        answer[kind] = dict(q=q1/q0, days=new/old, capacity=[b/a for a, b in pairs],
                            daily=[(b/new)/(a/old) for a, b in pairs],
                            use=[(q1/b)/(q0/a) for a, b in reversed(pairs)])
    return answer


def history(night, expanded, supply, group, label, design):
    if group == "supply":
        root = supply/"histories"/label/design
        prev = read(supply/"rules"/label/"metadata.json")
        identity = prev["policy"], prev["correction"]
    elif group == "expanded":
        root = expanded/label/design
        prev, = [r for r in read(sl.t.sr.sp.ws.OUT)["cases"] if r["label"] == label]
        identity = prev["policy"], prev["file"]
    else:
        root = night/"交互A/ratio_paths"/("s"+group[-1]+"_"+label)/design
        prev, = [r for r in read(sl.t.mc.rj.OUT)["cases"] if
                 (r["s"], r["label"], r["design"]) == (int(group[-1]), label, design)]
        require(digest(root/"audit.json") == prev["archive"], "Archived #256 controls")
        identity = prev["policy"], prev["correction"]
    index = read(root/"audit.json")
    p = index["meta"]
    require((p["label"], p["design"]) == (label, design)
            and identity == (p["policy"], p["correction"]), "Frozen candidate")
    n, length, seed = origin.prior.SPEC[design]
    fields = ["state", "q", "passed", "sign"]
    if not group.startswith("reference"):
        fields += ["q_sc", "q_mica", "q_salt", "a_sc", "a_mica", "a_salt"]
    chunks = []
    for start, b in zip(range(0, length, 12), index["blocks"], strict=True):
        path = root/f"t{start}.npz"
        require(digest(path) == b["sha"] and b["time"] == start, "Original time order")
        with np.load(path, allow_pickle=False) as data:
            raw = data["raw"]
            require(np.isfinite(raw).all(), "Finite original conditions")
            good = (abs(raw).max(-1) <= 1.e-8) & (data["floor"] > 0.) & (data["settlement"] <= 1.e-12)
            require(good.shape == (12, n) and np.array_equal(good, data["passed"])
                    and (~good).sum() == b["failures"], "All fail flags")
            chunks.append({k: data[k] for k in fields})
    z = {k: np.concatenate([b[k] for b in chunks]).swapaxes(0, 1) for k in fields}
    draw = np.random.default_rng(seed).integers(16, size=(n, length-1))
    np.testing.assert_array_equal(z["sign"], np.column_stack([np.arange(n) % 16, draw]))
    return z, dict(archive=digest(root/"audit.json"), policy=p["policy"], correction=p["correction"],
                   failures=int((~z["passed"]).sum()), points=n*length)


def ratios(z, design, model, label):
    """Use levels at explicit calendar offsets. Hours chosen today enter tomorrow's state."""
    routes, fleet = origin.route(model, z["state"], z["q"], 1+int(label in ("line", "both")),
                                 1+int(label in ("ore", "both")))
    activity = z["state"][:, 1:, 20:23]*[.40, .35, .25]
    if "q_sc" in z:
        for j, name in enumerate(("sc", "mica", "salt")):
            close(routes[..., j], z["q_"+name][:, :-1])
            close(z["a_"+name][:, :-1], z["state"][:, 1:, 20+j])
    values = {"primary": [], "sc": []}
    flags, initial = [], []
    for start in origin.prior.STARTS[design]:
        idx = np.array(SLOTS)+start
        require(start+len(DATES) <= fleet.shape[1], "Do not extend the last successor")
        flags.extend((~z["passed"][:, start:start+26]).any(1))
        initial.extend((~z["passed"][:, start:start+22]).any(1))
        def levels(v):
            return v[:, idx].sum(-1).T
        k0, k1 = levels(fleet)
        p0, p1 = levels(z["q"])
        for kind, qty, hours in [("primary", z["q"], activity.sum(-1)),
                                 ("sc", routes[..., 0], activity[..., 0])]:
            q0, q1 = levels(qty)
            a0, a1 = levels(hours)
            require(min(q0.min(), q1.min(), k0.min(), k1.min(), a0.min(), a1.min()) > 0, "Positive totals")
            x = np.column_stack([q1/q0, k1/k0, (q1/k1)/(q0/k0), (a1/k1)/(a0/k0),
                                 (q1/a1)/(q0/a0), (q1/p1)/(q0/p0)])
            close(x[:, 0], x[:, 1]*x[:, 3]*x[:, 4])
            close(x[:, 0], x[:, 5]*p1/p0)
            values[kind].extend(x)
    return {k: np.asarray(x) for k, x in values.items()}, np.asarray(flags), np.asarray(initial)


def stats(x, bad, y):
    z = np.sort(x, axis=0)
    ceiling = max(y["capacity"])*z[-1, 2]
    use = y["use"]
    def hits(i, band):
        return sum(int(min(band) <= v <= max(band)) for v in z[:, i])
    return dict(n=len(z), flagged=int(bad.sum()), minimum=z[0], maximum=z[-1],
                median=(z[len(z)//2-1]+z[len(z)//2])/2, capacity_hits=hits(1, y["capacity"]),
                load_hits=hits(2, use), generous=ceiling, missing=min(use)/z[-1, 2]-1.)


def local(night, expanded, supply, market, out):
    v = public()
    require(read(out/"audit.json") == v, "Private and published certificate")
    evidence = read(sl.sm.OUT)
    measured = real(market.parent)
    for k, target in measured.items():
        for name, value in target.items():
            close(value, v["observed"][k][name])
    detail = rows(out/"scales.csv", v["local_sha256"]["scales.csv"])
    require(len(detail) == 8448 and list(detail[0]) == ["group", "label", "route", "index", "flagged", *COLS],
            "Raw window ledger")
    model = sl.t.rule.ss.ja.Joint(dict(s=4, label="separate"))
    signature = fingerprints(sl.sm.FILES)
    offset = 0
    cases = iter(v["cases"])
    for group, label in origin.CASES:
        folder = market/group/label
        rec = read(folder/"summary.json")
        archive = folder/"windows.npz"
        sha = digest(archive)
        source = [r["source"] for r in evidence["results"] if (r["group"], r["label"]) == (group, label)]
        require(rec["sha256_lf"] == signature and rec["plan"] == sl.sm.PLAN
                and (rec["group"], rec["label"]) == (group, label) and source == [sha]*6
                and rec["sha"] == sha and list(rec["inputs"]) == list(origin.prior.SPEC),
                "Matched #299 market archives")
        blocks = []
        for design in origin.prior.SPEC:
            z, info = history(night, expanded, supply, group, label, design)
            require(info == rec["inputs"][design], "Same tapes and policy")
            blocks.append(ratios(z, design, model, label))
        flags = np.concatenate([b for _, b, _ in blocks])
        with np.load(archive, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["flags"], np.concatenate([b for _, _, b in blocks]))
        for k in KINDS:
            x = np.vstack([b[k] for b, _, _ in blocks])
            tab = detail[offset:offset+352]
            offset += len(tab)
            require(x.shape == (352, 6) and all((r["group"], r["label"], r["route"], r["index"],
                    r["flagged"]) == (group, label, k, str(i), str(flags[i])) for i, r in enumerate(tab)),
                    "Window address and 26-level flags")
            close(x, [[float(row[field]) for field in COLS] for row in tab])
            report = next(cases)
            require(report["accounting_error"] == max(rec["error"].values()), "Same route recovery")
            for col, value in stats(x, flags, measured[k]).items():
                close(value, report[col])
    require(offset == len(detail) and next(cases, None) is None, "Ledger exhausted")
    print("Verified both 10-month level sums, 4,224 windows and 8,448 route rows")


class Limits(unittest.TestCase):
    def test_certificate(self):
        public()

    def test_totals_and_mix(self):
        # Outside levels must have no effect on the two 10-month totals.
        q = np.full((2, 26), 9.)
        q[:, SLOTS[0]] = np.arange(1, 11)
        q[:, SLOTS[1]] = np.arange(11, 21)
        q[1, 24] += 2
        fleet = np.ones_like(q)
        fleet[:, SLOTS[1]] = 2.
        hours = fleet*.4
        hours[0, 15] *= 1.5
        total = q+2
        expected = []
        for j, value in enumerate((155., 157.)):
            h = 2.1 if j == 0 else 2.
            expected.append([value/55, 2., value/110, h/2., value/(55*h), (value/(value+20))/(55/75)])
        close(sl.measures(q, True, fleet, hours, total), expected)
        q[:, [0, 1, 2, 13, 14, 25]] *= 10.
        close(sl.measures(q, True, fleet, hours, q+2), expected)
        with self.assertRaises(ValueError):
            sl.measures(q, True, fleet, hours, q)

    def test_separate_endpoints(self):
        # Peak loading and maximum simulated fleet occur on different histories.
        # Include the failed history and count equality at both endpoints.
        x = np.array([[1., 2., .5, 1., .5, 1.], [1.5, 1., 1.5, 1., 1.5, 1.]])
        bad = np.array([False, True])
        y = dict(q=2., capacity=[1., 1.2, 4/3], use=[1.5, 5/3, 2.])
        s = sl.bounds(x, y, bad)
        self.assertEqual((s["flagged"], s["capacity_hits"], s["load_hits"]), (1, 1, 1))
        close([s["generous"], s["missing"]], [2., 0.])
        for k, value in stats(x, bad, y).items():
            close(s[k], value)
        y.update(q=3., use=[2.25, 2.5, 3.])
        close(sl.bounds(x, y, bad)["missing"], .5)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--local"]:
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
