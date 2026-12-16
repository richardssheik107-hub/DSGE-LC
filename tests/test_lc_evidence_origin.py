from unittest import TestCase

import numpy as np

from scripts.lc_evidence import origin as o


class PhysicalOrigin(TestCase):
    def test_national_vs_product(self):
        x = o.Origin([8], [3], [1], [0, 0])
        r, w = x.interval([10])
        self.assertAlmostEqual(r["lower"], 0.2)
        self.assertAlmostEqual(r["upper"], 0.3)
        self.assertAlmostEqual(w["lower"]["reexport"][0] * x.scale, 1)
        self.assertAlmostEqual(w["upper"]["reexport"][0], 0)
        y, _ = x.interval([5])
        self.assertAlmostEqual(y["lower"], 0.0)
        self.assertAlmostEqual(y["upper"], 0.6)
        a, _ = o.Origin([8], [3], [1], [0, 0], exports="domestic").interval([10])
        self.assertAlmostEqual(a["lower"], 0.3)
        b, _ = o.Origin([8], [3], [1], [0, 0], exports="foreign").interval([10])
        self.assertAlmostEqual(b["upper"], 0.2)

    def test_dates_preserved(self):
        r = o.Origin([4, 4], [1, 1], [0, 0], [0, 0, 0])
        z, w = r.interval([2, 7])
        self.assertFalse(z["feasible"])
        self.assertIsNone(z["lower"])
        self.assertEqual(w, {})
        z, w = r.interval([2, 7], 1)
        self.assertTrue(z["feasible"])
        self.assertAlmostEqual(z["lower"], 1 / 9)
        self.assertAlmostEqual(z["upper"], 2 / 9)
        interior, _ = r.interval([6, 1], 1, "inside")
        trimmed, _ = r.interval([6, 1], 1, "trimmed")
        self.assertFalse(interior["feasible"])
        self.assertTrue(trimmed["feasible"])

    def test_stock_and_origin(self):
        a = o.Origin([4], [1], [0], [1, 0])
        b = o.Origin([4], [1], [0], [1, 0], 1)
        self.assertAlmostEqual(a.interval([5])[0]["lower"], 0)
        self.assertAlmostEqual(b.interval([5])[0]["lower"], 0.2)
        with self.assertRaises(ValueError):
            o.Origin([2], [1], [3], [4, 0])
        with self.assertRaises(ValueError):
            o.Origin([2], [1], [0], [0, 9])

    def test_random_certificate(self):
        rng = np.random.default_rng(2026121604)
        for n in (2, 4, 7):
            for forced in ["foreign", "domestic", "free"]:
                q, m = rng.uniform(2, 6, size=(2, n))
                x = rng.uniform(0, 1, n)
                s = rng.uniform(0.05, 2.0, n + 1)
                f = o.Origin(q, m, x, s, rng.uniform(), forced)
                d = (q + m - x - np.diff(s)) * rng.uniform(0.25, 1, n)
                for lag in range(min(3, n)):
                    z, _ = f.interval(d, lag)
                    self.assertTrue(z["feasible"])
                    self.assertLess(z["max_gap"], 1e-8)

    def test_report(self):
        r = o.verify()
        self.assertEqual(r["variants"], 628)
        self.assertEqual(r["infeasible"], 24)
        self.assertGreater(r["national"][0]["lower"][0], 0.16)
        select = o.feed.subset
        self.assertEqual(
            select(r["cathodes"], route="ordinary", window="book", lag=0)[0]["includes_zero"], 8
        )
        self.assertEqual(
            select(r["cathodes"], route="ordinary", window="plus_rounded", lag=0)[0]["includes_zero"], 4
        )
        self.assertEqual(
            select(r["assumptions"], route="ordinary", opening=1, exports="free")[0]["includes_zero"], 0
        )
