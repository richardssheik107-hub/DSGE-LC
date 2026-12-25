"""#402. Portable price slices, local publication timing and signed discrepancies."""
from itertools import combinations
import unittest

import numpy as np

from scripts.lc_evidence import live_supply_gap as g


class SliceTests(unittest.TestCase):
    def test_exhaustive_pair_interpolation(self):
        rng = np.random.default_rng(402)
        for _ in range(8):
            p = rng.integers(-4, 5, 36).astype(float)
            q = rng.normal(size=len(p))
            targets = np.linspace(-5., 5., 21)
            cuts, err, _ = g.cuts(p, q, targets)
            self.assertLessEqual(err, g.TOL)
            for z, edges in zip(targets, cuts, strict=True):
                if not p.min() <= z <= p.max():
                    self.assertIsNone(edges)
                    continue
                possible = list(q[p == z])
                for i, j in combinations(range(len(p)), 2):
                    if p[i] != p[j]:
                        t = (z-p[i])/(p[j]-p[i])
                        if 0 <= t <= 1:
                            possible.append((1-t)*q[i]+t*q[j])
                np.testing.assert_allclose([s["value"] for s in edges],
                                           [min(possible), max(possible)], rtol=0., atol=1.e-12)

    def test_vertical_stacks_and_infeasible_price(self):
        p, q = [0., 0., 1., 1., 1.], [0., 2., .5, .5, 1.]
        cuts, _, _ = g.cuts(p, q, [-1.e-12, 0., .5, 1., 1.+1.e-12])
        self.assertIsNone(cuts[0])
        self.assertIsNone(cuts[-1])
        for span, value in zip(cuts[1:4], [[0., 2.], [.25, 1.5], [.5, 1.]], strict=True):
            self.assertEqual([z["value"] for z in span], value)
        self.assertAlmostEqual(g.gap(2., .25, 1.5), .5)
        self.assertAlmostEqual(g.gap(.2, .25, 1.5), -.05)
        self.assertEqual(g.gap(1., .25, 1.5), 0.)
        with self.assertRaises(ValueError):
            g.cuts([0., 0.], [1., 2.], [0.])

    def test_collinear_and_day_shift(self):
        edges, _, _ = g.cuts([-1., 0., 1.], [0., 1., 2.], [.75])
        self.assertEqual([z["value"] for z in edges[0]], [1.75, 1.75])
        amount, low, high, days = .1, -.05, .06, np.log(31/28)
        self.assertAlmostEqual(g.gap(amount, low, high), g.gap(amount-days, low-days, high-days))
        self.assertNotEqual(g.gap(amount, low, high), g.gap(amount-days, low, high))

    def test_same_day_plan_is_not_known(self):
        row = dict(forecast="2025-04-15 08:30", release="2025-05-04 15:32", target="2025-04",
                   prior=100., planned=113., reported=95., prior_half=.5, plan_half=.5, actual_half=.5,
                   flags="sample")
        days = np.log(30/31)
        value = g.issue(row, "2025-03-12", "2025-04-15", days, .06)
        self.assertEqual((value["visible"], value["same"], value["report_known"]), (0, 1, 0))
        self.assertAlmostEqual(value["pace"]+days+value["execution"]+value["bridge"], .06)
        self.assertGreater(value["pace"], 0.)
        self.assertLess(value["execution"], 0.)
        self.assertLess(value["plan_low"], value["planned"])
        earlier = g.issue(row, "2025-03-12", "2025-04-16", days, .06)
        self.assertEqual((earlier["visible"], earlier["before_month"]), (1, 0))

    def test_same_witness_inventory_free_accounting(self):
        q0, q1 = np.array([[4., 1., 2.]]), np.array([[3., 2., 4.]])
        u0, u1 = np.array([[.7, .5, .2]]), np.array([[.6, .8, .4]])
        parts = g.routes(q0, q1, u0, u1)
        self.assertAlmostEqual(float(sum(parts[k] for k in g.COMP)[0]), np.log(9/7))
        self.assertAlmostEqual(float(parts["sc_q"][0]-parts["rest_q"][0]), np.log(3/8))
        self.assertGreater(float(parts["rest_use"][0]), 0.)
        self.assertLess(float(parts["sc_use"][0]), 0.)

    def test_summary_coverage(self):
        if not g.OUT.exists():
            self.skipTest("Run #402 to create the audited aggregate comparison")
        result = g.validate(g.read(g.OUT))
        self.assertEqual(result["n"], 56)
        for row in result["panels"].values():
            self.assertEqual(row["joint_out"]+row["supported"]-14, row["channels"]["q"]["misses"])
            self.assertEqual(row["channels"]["q"]["misses"], row["channels"]["q"]["robust"])
            self.assertEqual(row["strict"]["first"]["plan"], row["strict"]["same_side_plan"])
            self.assertNotIn("month", row)


if __name__ == "__main__":
    unittest.main()
