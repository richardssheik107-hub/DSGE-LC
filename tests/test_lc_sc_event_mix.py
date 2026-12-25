"""#313. Check both contrasts independently on the finite sign support.

--local ENTRY_REPLAY NOTICE OUT uses no solver and no policies.
"""
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import sc_event_mix as study
from scripts.lc_evidence.record import digest, read, require, rows
from tests import test_lc_sc_notice_read as previous


old = previous.prior
TAGS = ["surprise", "announced"]
EVENTS = dict(base="base", slots="later", cap="later_cap", joint="later_joint")
FIELDS = ["sc", "other", "spot", "total", "inv", "physical", "reserve"]
PAIRS = [(0, 1), (0, 2), (1, 2)]
N = 256
THRESHOLDS = [0., 1.e-8, 1.e-7]
near = old.near


def public():
    v = study.validate(read(study.OUT))
    original = read(study.er.OUT)
    rerun = previous.public(read(study.nr.OUT))
    p = v["plan"]
    require(p["timings"] == TAGS and p["events"] == EVENTS and p["fields"] == FIELDS
            and p["pairs"] == [[FIELDS[i], FIELDS[j]] for i, j in PAIRS]
            and p["direction_floor"] == 1.e-8 and p["sensitivity"] == [0., 1.e-7]
            and p["support"]["weight"] == "1/256" and p["support"]["n"] == N
            and set(v["local_sha256"]) == {"nodes.csv"}, "Finely matched support")
    for r in v["cases"]:
        e, t, g = r["event"], r["timing"], r["growth"]
        if e != "base":
            target = rerun["impact"][e][0] if t == "surprise" else original["changes"][EVENTS[e]+"-base"][1]
            for k, key in zip(FIELDS, ("q_sc", None, "spot", "q", "inv", "physical", "reserve"), strict=True):
                if key:
                    measure = "delta" if key == "reserve" else "pct"
                    near(r["effect"]["fields"][k][measure], target[key][0], 2.e-11)
        for row in [g]+([r["effect"]] if e != "base" else []):
            field = row["fields"]
            near(field["sc"]["delta"]+field["other"]["delta"], field["total"]["delta"])
            for a, b in PAIRS:
                i, j = FIELDS[a], FIELDS[b]
                stat = row["pairs"][i+"_"+j]
                lo, z, hi = field[i]["count"]
                down, flat, up = field[j]["count"]
                require(max(z, flat) <= stat["flat"] <= z+flat
                        and max(0, lo+up-N, hi+down-N) <= stat["opposite"] <= min(lo, up)+min(hi, down)
                        and (stat["opposite"] % 4 == 0), "Paired signs and fourfold multiplicity")
        require(sum(g["transition"][2]) == N, "All matched base nodes co-move")
    return v


def extract(path, digest_expected, dates, restricted):
    require(digest(path) == digest_expected, "Source archive")
    result = []
    with np.load(path, allow_pickle=False) as a:
        for t in dates:
            z = {k[3:]: a[k] for k in a.files if k.startswith(f"t{t}_")}
            stats = old.node(z, t, restricted and t == 1)
            require(stats["failed"] == 0 and stats["hits"] == (32 if restricted and t == 1 else 0),
                    "Every row, residual, capacity and input limit")
            old.physical(z)
            # Alternative identities for both routes, spot and each type of stock.
            sc = z["own_sc"]+z["toll_sc"]
            spot = z["forecast"]-z["premium"]-z["basis"]
            inv = z["physical"]-z["earmarked"]-z["client"]
            phys = z["q"]+.99*z["state"][:, 18]-z["ds"]-.75*z["state"][:, 19]
            ore = 1.+z["before"]+z["arrivals"]-z["use"]
            data = np.column_stack([sc, z["q"]-sc, spot, z["q"], inv, phys, ore])
            result.append((z["state"], data))
    return result


def histories(archive, notice):
    past, new = read(study.er.OUT), read(study.nr.OUT)
    paths = {k: [] for k in product(TAGS, EVENTS)}
    for s in range(0, 16, 2):
        f, g = archive/str(s), notice/str(s)
        require(digest(f/"audit.json") == past["hashes"][s//2]
                and digest(g/"audit.json") == new["records"][s//2]["archive"], "Source chain")
        first, later = read(f/"audit.json"), read(g/"audit.json")
        for event, code in EVENTS.items():
            cap = event in ("cap", "joint")
            (x, start), (y, end) = extract(f/(code+".npz"), first["cases"][code]["sha"], (0, 1), cap)
            near(x[:, :4], old.EPS[s:s+2])
            near(x[:, 4:], np.tile(old.ANCHOR, (2, 1)))
            if event == "base":
                control, initial = y, start
            np.testing.assert_array_equal(y[:, :4], control[:, :4])
            file = g/(event+"_check.json")
            require(digest(file) == later["records"][event], "Surprise mapping")
            (late, realized), = extract(file.with_suffix(".npz"), read(file)["sha"], (1,), cap)
            np.testing.assert_array_equal(late, control)
            # Direct address for both signs includes collateral innovations.
            for u, w in product(range(2), range(16)):
                j = 16*u+w
                near(y[j, :4]-[y[j, 23], .75*x[u, 1], .70*x[u, 2], .80*x[u, 3]], old.EPS[w])
                near(y[j, [4, 18, 25]], start[u, [3, 4, 6]]-[0., 0., 1.])
                paths["announced", event].append([start[u], end[j]])
                paths["surprise", event].append([initial[u], realized[j]])
    result = {k: np.asarray(p) for k, p in paths.items()}
    for x in result.values():
        require(x.shape == (256, 2, 7), "All dates and outcomes")
        panel = x.reshape(8, 2, 8, 2, 2, 7)
        for a, b in product(range(2), repeat=2):
            near(panel[:, a, :, b], panel[:, 0, :, 0])
    return result


def direction(x, tol=1.e-8):
    return (x > tol).astype(int)-(x < -tol).astype(int)


def ratings(x, tol):
    return [int(np.count_nonzero(a)) for a in (x < -tol, abs(x) <= tol, x > tol)]


def measure(x, y, expected, ref=None):
    z = np.log(x/y) if ref is not None else x-y
    for i, key in enumerate(FIELDS):
        a = expected["fields"][key]
        d = z[:, i]
        require([a["sensitivity"][0], a["count"], a["sensitivity"][1]] ==
                [ratings(d, t) for t in THRESHOLDS], "All direction bands")
        near([a["min_abs"], a["mean"], a["delta"], a["pct"]],
             [min(abs(d)), sum(d)/N, sum(x[:, i]-y[:, i])/N, 100*sum(x[:, i]-y[:, i])/sum(y[:, i])],
             2.e-11)
    for i, j in PAIRS:
        p = expected["pairs"][FIELDS[i]+"_"+FIELDS[j]]
        a, b = z[:, i], z[:, j]
        opposite = [int(np.sum(((a > t) & (b < -t)) | ((a < -t) & (b > t)))) for t in THRESHOLDS]
        require(opposite == [p["sensitivity"][0], p["opposite"], p["sensitivity"][1]]
                and p["share"] == opposite[1]/N
                and p["flat"] == np.count_nonzero((abs(a) <= 1.e-8) | (abs(b) <= 1.e-8)), "Opposite signs")
        u, v = a-a.mean(), b-b.mean()
        if min(u@u, v@v) <= N*1.e-16:
            require(p["corr"] is None, "Degenerate support")
        else:
            near((u@v)/np.sqrt((u@u)*(v@v)), p["corr"], 1.e-9)
    if ref is None:
        return
    near(np.std(z[:, 0]-z[:, 1], ddof=1)/np.std(z[:, 3], ddof=1), expected["relative"], 1.e-11)
    def product_sign(g):
        return direction(g[:, 0])*direction(g[:, 1])
    transition = np.zeros((3, 3), int)
    actual = product_sign(z)
    np.add.at(transition, (product_sign(ref)+1, actual+1), 1)
    np.testing.assert_array_equal(transition, expected["transition"])
    centered = z-z.mean(0)
    translated = ref-ref.mean(0)+z.mean(0)
    near(translated.mean(0), z.mean(0))
    near(translated-translated.mean(0), ref-ref.mean(0))
    a = product_sign(translated) < 0
    require(expected["exploratory"] == dict(centered=int((product_sign(centered) < 0).sum()),
                                            shifted=int(a.sum()), disagreements=int((a != (actual < 0)).sum())),
            "Shift arithmetic")


def local(archive, notice, out):
    v = public()
    require(v == read(out/"audit.json"), "Local and portable record")
    data = rows(out/"nodes.csv", v["local_sha256"]["nodes.csv"])
    require(len(data) == 8*N, "All ledger rows")
    lookup = histories(archive, notice)
    near(abs(lookup["surprise", "base"]-lookup["announced", "base"]).max(), v["placebo"])
    for idx, r in enumerate(v["cases"]):
        timing, event = r["timing"], r["event"]
        start, end = lookup[timing, event].transpose(1, 0, 2)
        a, b = lookup[timing, "base"].transpose(1, 0, 2)
        base = np.log(b/a)
        measure(end, start, r["growth"], base)
        if event != "base":
            measure(end, b, r["effect"])
        expected = dict(t0=start, t1=end, growth=np.log(end/start), opening=start-a, effect=end-b)
        near(expected["growth"]-base, np.log(end/b)-np.log(start/a))
        block = data[idx*N:(idx+1)*N]
        require([(s["timing"], s["event"], int(s["first"]), int(s["second"])) for s in block] ==
                [(timing, event, p, q) for p, q in product(range(16), repeat=2)], "Ordered matched signs")
        for k, arr in expected.items():
            near([[float(row[k+"_"+j]) for j in FIELDS] for row in block], arr)
            if k in ("effect", "growth"):
                np.testing.assert_array_equal([[int(row[k+"_sign_"+j]) for j in FIELDS] for row in block],
                                              direction(arr))
    print("Verified 8 x 256 nodes, 6 matched contrasts and all sign, covariance and translation diagnostics")


class EventMix(unittest.TestCase):
    def test_published(self):
        public()

    def test_threshold(self):
        a = np.array([0., 1.e-8, -1.e-8, np.nextafter(1.e-8, 1.), np.nextafter(-1.e-8, -1.)])
        np.testing.assert_array_equal(study.signs(a, 1.e-8), [0, 0, 0, 1, -1])
        r = study.summarize(np.ones((256, 7)), np.ones((256, 7)))
        for d in r["pairs"].values():
            self.assertIsNone(d["corr"])
            self.assertEqual((d["flat"], d["opposite"]), (256, 0))

    def test_shift_and_sign(self):
        x = np.ones((256, 7))
        v = np.linspace(-.1, .1, 256)
        y = x*np.exp(v[:, None])
        y[:, 0] *= np.exp(.2)
        y[:, 1] *= np.exp(-.2)
        u = study.summarize(y, x, np.tile(v[:, None], (1, 7)))
        self.assertEqual(u["pairs"]["sc_other"]["opposite"], 256)
        self.assertAlmostEqual(u["pairs"]["sc_other"]["corr"], 1.)
        self.assertEqual(u["exploratory"], dict(centered=0, shifted=256, disagreements=0))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--local"]:
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
