"""Independent stock vintages and direct OLS on every origin, with failure flags retained."""
import gzip
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import long_market as lm
from scripts.lc_evidence.record import digest, read, require


def direct(z, t, share):
    sl = slice(t-20, t-4)
    p, q, i, f, physical = [z[k][:, sl] for k in ("spot", "q", "inv", "forward", "physical")]
    y = np.stack([np.diff(np.log(p)), np.diff(np.log(q)),
                  np.diff(np.log((1-share)*i+share*physical)), (np.log(f)-np.log(p))[:, 1:]], axis=2)
    output = []
    for x in y:
        a = np.column_stack([np.ones(15), x[:, :2]])
        r = x[:, 2:]-a@np.linalg.lstsq(a, x[:, 2:], rcond=None)[0]
        output.append(np.r_[np.corrcoef(x.T)[np.triu_indices(4, 1)],
                            np.corrcoef(r.T)[0, 1], x.std(0, ddof=1)])
    return np.array(output)


class TestLongMarket(unittest.TestCase):
    def test_split(self):
        starts = lm.STARTS
        self.assertEqual(starts["early_fixed"], [20, 36])
        self.assertEqual(starts["late_fixed"], [60, 76, 92])
        self.assertEqual(starts["rolling"], list(range(20, 105)))
        self.assertEqual(starts["early_rolling"]+starts["crossing"]+starts["late_rolling"],
                         starts["rolling"])
        for first, last, key in [(20, 59, "early"), (60, 119, "late")]:
            levels = [j for t in starts[key+"_fixed"] for j in range(t, t+16)]
            self.assertEqual(len(levels), len(set(levels)))
            self.assertTrue(min(levels) >= first and max(levels) <= last)

    def test_failure_accounting(self):
        bad = np.zeros((16, 120), bool)
        bad[0, [18, 25, 40]] = True
        bad[1, 60] = True
        bad[2, 119] = True
        self.assertEqual(lm.flags(bad, [20, 36]), dict(direct=2, prior=2, through_end=2, ever=6))
        self.assertEqual(lm.flags(bad, [60, 76, 92]), dict(direct=1, prior=5, through_end=6, ever=9))
        self.assertEqual(lm.flags(bad, [104]), dict(direct=1, prior=2, through_end=3, ever=3))

    def test_signed_stock(self):
        m = SimpleNamespace(p=SimpleNamespace(inventory_survival=.99), ns=27, e=.25, tau=.5,
                            late=.25, share=.25)
        rng = np.random.default_rng(145)
        q, i, c, p, f = (rng.uniform(a, b, 1600) for a, b in
                          ((.18, .27), (.02, .06), (.12, .16), (1., 2.), (1., 2.)))
        x = np.zeros((1600, 27))
        x[:, 0] = np.arange(1600)
        for k, u in [(4, q), (5, c), (18, i)]:
            x[:, k] = np.roll(u, 16)
        due = .75*c+.25*x[:, 5]
        x[:, 19] = np.roll(due, 16)
        e, old = .25*due/.99, .99*x[:, 18]
        gap = .25*(q+old-i-e)-old
        self.assertLess(gap.min(), 0.)
        data = dict(q=q, inv=i, spot=p, forward=f, physical=i+e, due_next=due, c=c,
                    earmarked=e/2, client=e/2, hurry=np.maximum(gap, 0.))

        def policy(state):
            return {k: v[state[:, 0].astype(int)] for k, v in data.items()}

        raw = [dict(x=y, current={k: v[j] for k, v in data.items()}, current_gap=gap[j], basis=f[j]-p[j])
               for j, y in enumerate(x)]
        z, checks = lm.reconstruct(m, policy, raw)
        self.assertLess(max(checks.values()), 1.e-12)
        np.testing.assert_allclose(z["physical"].T.ravel(), i+e, atol=1.e-12, rtol=0.)
        raw[15]["current_gap"] += .001
        with self.assertRaises(ValueError):
            lm.reconstruct(m, policy, raw)

    def test_same_metric(self):
        rng = np.random.default_rng(118)
        z = {k: np.exp(.05*rng.normal(size=(2, 100))) for k in [*lm.FIELDS, "physical"]}
        z["physical"] += z["inv"]
        y, lo, vertex = lm.scores(z)
        for t in (20, 44, 45, 59, 60, 104):
            for j, share in enumerate((0., .5, 1.)):
                np.testing.assert_allclose(y[:, t-20, j], direct(z, t, share), atol=1.e-10, rtol=0.)
        self.assertTrue((lo <= vertex+1.e-12).all())

    @unittest.skipUnless(lm.OUT.exists(), "Result not published")
    def test_record(self):
        v = lm.validate(read(lm.OUT))
        self.assertEqual([v["groups"][k]["rolling"]["n"] for k in lm.PLAN["groups"]], [1360]*3)
        self.assertFalse(v["estimation_ready"])


def local(root, out):
    v = lm.validate(read(out/"audit.json"))
    if lm.OUT.exists():
        require(v == read(lm.OUT), "Different public summary")
    lo, hi = v["bounds"]["partial"]
    qlo, qhi = v["bounds"]["qb"]
    for key, summary in v["groups"].items():
        path = root/("宽域检查"+key)/"nodes.jsonl.gz"
        require(digest(path) == read(lm.lr.OUT)[key]["nodes"], "Original rows")
        with gzip.open(path, "rt", encoding="utf8") as stream:
            grid = {(u["index"], u["t"]): u["result"] for line in stream
                    if (u := json.loads(line))["tag"] == "paths"}
        levels = np.empty((16, 100, 5))
        for j in range(16):
            misses = []
            for t in range(3, 120):
                r = grid[j, t]
                if not (r["peak"] <= 1.e-8 and r["floor"] > 0 and abs(r["settlement"]) <= 1.e-12):
                    misses.append(t)
                if t >= 20:
                    x = r["x"]
                    q, p, i, f = [r["current"][k] for k in ("q", "spot", "inv", "forward")]
                    phys = q-2.97*x[18]-4.*r["current_gap"]
                    if t < 119:
                        phys = i+.25*grid[j, t+1]["x"][19]/.99
                    levels[j, t-20] = [q, p, i, f, phys]
            require(misses == summary["failures"][j], "Every failure")
        z = dict(zip(["q", "spot", "inv", "forward", "physical"], levels.transpose(2, 0, 1)))
        for label, lam in (("free", 0.), ("half", .5), ("all", 1.)):
            a = np.stack([direct(z, t, lam) for t in range(20, 105)], axis=1)
            for name, starts in lm.STARTS.items():
                data = a[:, np.array(starts)-20]
                result = summary[name]["views"][label]
                np.testing.assert_allclose(np.median(data, axis=(0, 1)), result["median"],
                                           rtol=0., atol=1.e-10)
                partial, qb = data[:, :, 6], data[:, :, 4]
                inside = (partial >= lo) & (partial <= hi)
                require(inside.sum() == result["inside"] and inside.any(1).sum() == result["paths"]
                        and (inside & (qb >= qlo) & (qb <= qhi)).sum() == result["joint"], "Frequency")
                require(partial.min()+1.e-10 >= summary[name]["lower"], "Continuous bound")
    print("Checked 48 complete ledgers, 4,080 windows, three inventory views by independent OLS")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--local":
        local(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        unittest.main()
