"""Joint sample, denominator, timing, block-mass and sign-policy checks without private data."""
from copy import deepcopy
from itertools import product
import unittest

import numpy as np

from scripts.lc_evidence import target_precision as tp, target_precision_bridge as bridge
from scripts.lc_evidence.record import read

tm, tc, follow = tp.tm, tp.tc, tp.follow


class Calendars(unittest.TestCase):
    def test_shared_endpoints(self):
        for n in (11, 15, 20):
            for w in (1, 3):
                left, mask = tm.cut_masks(n, w)
                self.assertEqual(len(mask), n+4-w)
                for a, keep in zip(left, mask, strict=True):
                    drop = set(range(a, a+w))
                    expected = [not drop.intersection(range(t-2, t+2)) for t in range(n)]
                    np.testing.assert_array_equal(expected, keep)
        # The three-month tail includes only three affected terminal rows.
        self.assertEqual(mask[-1].sum(), 17)
        _, one = tm.cut_masks(20, 1)
        self.assertEqual(one[-1].sum(), 19)

    def test_gap_control(self):
        g = np.array([-.5, -.25, .25, .5])
        a = {"s": g, "o": -g, "t": -2*g}
        r = tm.associations(a, np.ones((1, 4)), {"now": ("s", "o"), "future": ("o", "t")})
        self.assertAlmostEqual(r["gap"].item(), -2.)
        # Equal spots cause an undefined correlation. The mass remains visible.
        a["o"][:] = .4
        r = tm.associations(a, np.ones((1, 4)), {"now": ("s", "o")})
        self.assertTrue(np.isnan(r["now"].item()))
        self.assertEqual(tm.quantiles(r["now"], np.array([4])), dict(valid=0, values=[]))
        with self.assertRaises(ValueError):
            tm.solid(r)

    def test_direct_blocks(self):
        a = np.array([2., 9., 4., -2., -7., 4.])
        b = np.array([3., 0., -5., 2., 7., -1.])
        weights, mass = tm.exact_blocks(6, 2)
        r = tm.associations(dict(a=a, b=b), weights, {"ab": ("a", "b")})["ab"]
        direct = []
        for starts in product(range(5), repeat=3):
            idx = [s+j for s in starts for j in range(2)]
            direct.append(np.corrcoef(a[idx], b[idx])[0, 1])
        np.testing.assert_allclose(np.sort(np.repeat(r, mass)), np.sort(direct), atol=1.e-12)
        v = tm.quantiles(r, mass)
        self.assertEqual(v["valid"], 125)
        np.testing.assert_allclose(v["values"], np.sort(direct)[[6, 62, 118]], atol=1.e-12)
        with self.assertRaises(ValueError):
            tm.exact_blocks(20, 3)

    def test_fixed_label_calendar(self):
        days = ["2024-08-09", "2024-08-15", "2024-08-19"]
        self.assertEqual(tc.earlier(days, "2024-08-15", False), days[0])
        self.assertEqual(tc.earlier(days, "2024-08-15", True), days[1])
        with self.assertRaises(ValueError):
            tc.earlier(days, "2024-09-04", False)
        a = dict(month="2024-07", published_at="2024-08-14", first_mom_pct="4")
        b = dict(month="2024-08", published_at="2024-09-01")
        self.assertAlmostEqual(tc.report_before(a, b, "2024-08-15"), np.log(1.04))
        with self.assertRaises(ValueError):
            tc.report_before(a, b, "2024-08-14")

    def test_expanding_history(self):
        origins = np.arange(15)
        news = np.cos(origins)
        y = np.sin(origins)
        _, first = follow.replay(y, news, origins, origins+1)
        self.assertEqual(first[0]["origin"], 9)
        self.assertEqual(first[0]["known"], 8)
        y[8:] += 2.
        _, next_run = follow.replay(y, news, origins, origins+1)
        self.assertEqual(first[0]["adjusted"], next_run[0]["adjusted"])
        self.assertNotEqual(first[1]["adjusted"], next_run[1]["adjusted"])


class ModelCheck(unittest.TestCase):
    def test_policy_cross_products(self):
        # Exhaustively compare every sign combination, with no reliance on a solver.
        rng = np.random.default_rng(1409)
        factors = {k for p in tm.PAIRS.values() for k in p} | {"error"}
        x = {k: rng.normal(size=(11, 5)) for k in sorted(factors)}
        _, masks = tm.slices(11)
        m, caps = tm.model_terms(x, masks)
        signs = np.array(list(product([-1, 1], repeat=5)))
        for j, keep in enumerate(masks):
            series = {k: signs@g[keep].T for k, g in x.items()}
            center = {k: (w-w.mean(1, keepdims=True)).ravel() for k, w in series.items()}
            for k, (a, b) in tm.PAIRS.items():
                self.assertAlmostEqual(m[k][j], np.corrcoef(center[a], center[b])[0, 1])
            for k in tm.SCALES:
                self.assertLessEqual(np.max(series[k].std(1, ddof=1)), caps[k][j]+1.e-12)

    def test_one_clock_one_history(self):
        rng = np.random.default_rng(191)
        x = rng.normal(size=(69, 16, 4))
        x[:-1, 4] = x[1:, 0]
        signs = 2*rng.integers(0, 2, size=(18, 69, 4))-1
        tape = tm.kernels(x, np.arange(53, 68))
        gaps = {"core": .5, "extended": .35}
        result = follow.one(tape, signs.reshape(18, -1), gaps)
        direct = {key: np.zeros((2, 3), int) for key in gaps}
        for i, sign in enumerate(signs):
            z = np.stack([np.einsum("tjk,tk->j", x[:t+1], sign[t::-1]) for t in range(69)])
            for key, n in [("core", 11), ("extended", 15)]:
                p, q, s = np.diff(z[52:53+n, :3], axis=0).T
                b = z[53:53+n, 4]-z[53:53+n, 0]
                y = np.diff(z[53:54+n, 0])
                c = np.corrcoef([p, q, s, b, y])
                gap = c[0, 3]-c[3, 4]
                joint = c[0, 1] > 0 and c[0, 2] < 0 and c[0, 3] > 0 and gap > 0
                direct[key][i//9] += [joint, gap >= gaps[key], joint and gap >= gaps[key]]
        for key in direct:
            np.testing.assert_array_equal(direct[key], result[key])

    def test_pair_decomposition(self):
        rng = np.random.default_rng(52)
        p, x, c, a, h = rng.normal(size=(5, 20))
        fields = dict(growth=p, front=x, calendar=c, basis=x+c,
                      forward=a+h, between=h, first=a)
        keep = np.arange(20) % 3 != 0
        z = tp.legs.split(fields, keep)
        self.assertAlmostEqual(z["calendar_part"]+z["near_part"],
                               np.corrcoef(p[keep], (x+c)[keep])[0, 1])
        fields["basis"] += .01
        with self.assertRaises(ValueError):
            tp.legs.split(fields, keep)

    def test_hold_quantities_fixed(self):
        v = bridge.validate(read(bridge.OUT))
        data = v["joint"]["extended"]
        for row in data.values():
            self.assertGreater(row["pq"], 0)
            self.assertLess(max(row["common_last"], row["monthly"]), 0)
        for field in tp.PLAN["no_lead"]:
            self.assertEqual([z["matches"][field][0] for z in data.values()],
                             [96]*4+[102]+[0]*5)
        pattern = {k: (-1)**j for j, k in enumerate(bridge.METRICS)}
        m = np.array([list(pattern.values())]*3)
        m[1, 4] *= -1
        m[2, 1] *= -1
        self.assertEqual(bridge.count(pattern, m), [2, 1])

    def test_record_and_limits(self):
        v = tp.validate(read(tp.OUT))
        self.assertEqual(v["joint"]["core"]["n"], 11)
        self.assertEqual(v["joint"]["extended"]["n"], 15)
        self.assertEqual(v["joint"]["extended"]["model"]["fixed"]["all"], 0)
        self.assertEqual(v["joint"]["extended"]["model"]["cut3"]["all"], [0., 0.])
        self.assertGreater(v["simulation"]["results"]["extended"]["high"][0], 0)
        for key in ("core", "extended"):
            for z in v["joint"][key]["clocks"].values():
                for cut in ("cut1", "cut3"):
                    self.assertTrue(all(x[0] > 1 for x in z["scale_ratio"][cut].values()))
        legs = v["additional"]["legs"]
        self.assertEqual((legs["matched"], legs["balanced"]), (193, 13))
        self.assertTrue(all("early" not in w["full"] for w in legs["sessions"]["10"].values()))
        tamper = deepcopy(v)
        tamper["tenth"]["blocks5"]["draws"] += 1
        with self.assertRaises(ValueError):
            tp.validate(tamper)


if __name__ == "__main__":
    unittest.main()
