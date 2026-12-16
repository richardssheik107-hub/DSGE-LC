from unittest import TestCase

import numpy as np

from scripts.lc_evidence import stock_cover as c


class InventoryCoverage(TestCase):
    def test_fractional_program(self):
        m = c.origin.Origin([10], [5], [1], [2, 2])
        lo = c.share(m, 1, False, False)[0]
        hi = c.share(m, 1, False, True)[0]
        self.assertAlmostEqual(lo, 2 / 14)
        self.assertAlmostEqual(hi, 7 / 14)
        self.assertAlmostEqual(c.share(m, 2, False, False)[0], 0)
        self.assertAlmostEqual(c.share(m, 2, False, True)[0], 9 / 14)
        self.assertAlmostEqual(c.share(m, 2, True, True)[0], 7 / 12)
        with self.assertRaises(ValueError):
            c.share(m, 0.8, False, False)

    def test_early_month_can_bind(self):
        m = c.origin.Origin([10, 10], [5, 5], [1, 1], [1, 1, 8])
        a, v = c.backward(m, np.zeros(2), False)
        self.assertEqual(a, 4.0)
        self.assertAlmostEqual(c.minimum_lp(m, np.zeros(2), False)[0], 4.0)
        self.assertGreater(c.share(m, 1, False, False)[0], 0)
        self.assertAlmostEqual(c.share(m, 1, False, False)[1], 0)
        self.assertGreaterEqual(min(v - m.s), 0)

    def test_opening_and_completions(self):
        m = c.origin.Origin([10], [5], [1], [2.0, 2.0])
        d = np.array([1.3])
        self.assertIsNone(c.backward(m, d, True)[0])
        self.assertIsNone(c.minimum_lp(m, d, True)[0])
        self.assertAlmostEqual(c.backward(m, d, False)[0], 2.0)
        self.assertAlmostEqual(c.minimum_lp(m, d, False)[0], 2.0)

    def test_random_bounds(self):
        rng = np.random.default_rng(2026121606)
        for _ in range(12):
            m = c.origin.Origin(
                rng.uniform(3, 5, 5),
                rng.uniform(1.0, 4.0, 5),
                rng.uniform(0.0, 0.9, 5),
                rng.uniform(0.1, 2.0, 6),
            )
            need = rng.uniform(0, 2, 5)
            for flag in [True, False]:
                a, _ = c.backward(m, need, flag)
                b, _ = c.minimum_lp(m, need, flag)
                self.assertEqual(a is None, b is None)
                if a is not None:
                    self.assertAlmostEqual(a, b)
                left = c.share(m, 1.8, flag, False)[0]
                right = c.share(m, 1.8, flag, True)[0]
                self.assertLessEqual(left, right + 1e-8)

    def test_receipt(self):
        x = c.verify()
        d = x["weekly_denominator"]
        self.assertEqual((d["both"], d["not_compatible"]), (105, 39))
        z = c.feed.subset(x["zeros"], products="unrestricted", window="book", opening_fixed=False)[0]
        self.assertTrue(3.28 < z["multiple"][0] < 3.29)
        y = c.feed.subset(x["shares"], multiple=2, window="book", opening_fixed=False)[0]
        self.assertTrue(0.097 < y["lower"][0] < 0.099)
        self.assertFalse(d["used_in_model"] or x["estimates_coverage"] or x["estimated_trade_shock"])
