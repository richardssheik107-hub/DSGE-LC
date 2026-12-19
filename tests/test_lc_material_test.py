import unittest

import numpy as np

from scripts.lc_evidence import material_test as mt


class InventoryFraction(unittest.TestCase):
    def test_range_vs_trade(self):
        # The second month must release half of the stock envelope.
        q, d, s = np.array([3., 1.]), np.array([2., 2.]), np.full(3, 2.)
        r = mt.solve(q, s, d, 1, 0)
        self.assertAlmostEqual(r["value"], .5)
        n = np.array([4., .5])
        self.assertAlmostEqual(mt.solve(q, s, d, 1, 0, n)["value"], 2.)
        self.assertAlmostEqual(mt.solve(q + n, s, d, 1, 0)["value"], .25)

    def test_share_projection_is_not_an_all_or_nothing_choice(self):
        # Month one sets an upper bound, month two sets a lower bound.
        s = np.array([2., 4., 2.])
        q, d = np.array([4.5, 2.]), np.array([3., 3.])
        v = mt.solve(q, s, d, 1, 0)
        self.assertAlmostEqual(v["value"], 0.)
        lo, hi = mt.common_interval(q, s, d, 1, 0, v["share"][0])
        self.assertAlmostEqual(lo, .5, places=6)
        self.assertAlmostEqual(hi, .75, places=6)
        self.assertEqual(mt.first_shortage(q, s, d, 1, 0, 1., 1.), 0)

    def test_shortage_and_survival(self):
        q, d, s = np.array([1., 1.]), np.array([1., 2.]), np.ones(3)
        self.assertEqual(mt.solve(q, s, d, .99, 0)["failure"], 1)
        self.assertAlmostEqual(mt.solve(q, s, d, 1, 0)["value"], 1.)

    def test_no_double_spending_work_in_process(self):
        q, d, s = np.array([4., 1., 1.]), np.array([1., 1., 5.]), np.full(4, .1)
        self.assertEqual(mt.solve(q, s, d, 1, 1)["failure"], 2)
        r = mt.solve(q, s, d, 1, 2)
        self.assertAlmostEqual(r["value"], 0.)
        self.assertGreater(r["two"][2], 0)
        self.assertAlmostEqual(sum(r["fed"]) + r["one"][0] + sum(r["two"][:2]), sum(d))
        self.assertTrue(np.all(r["one"] + r["two"] <= d + 1e-9))
        self.assertTrue(np.all(r["fed"] <= q + 1e-9))

    def test_optimistic_two_month_lead_still_has_limits(self):
        q, d, s = np.ones(4), np.full(4, 5.), np.ones(5)
        self.assertEqual(mt.solve(q, s, d, 1, 2)["failure"], 2)

    def test_invalid_inputs(self):
        for v in [np.array([0.]), np.array([np.nan]), np.ones(2)]:
            with self.assertRaises(ValueError):
                mt.solve(np.ones(1), np.ones(2), v, 1., 0)
        with self.assertRaises(ValueError):
            mt.solve(np.ones(1), np.ones(2), np.ones(1), 1., 3)


if __name__ == "__main__":
    unittest.main()
