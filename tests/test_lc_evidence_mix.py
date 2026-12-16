from unittest import TestCase

import numpy as np

from scripts.lc_evidence import mix as m


class Mix(TestCase):
    def test_monthly_exposure(self):
        model = m.origin.Origin([2.0, 3.0], [1.0, 1.0], [0.0, 0.0], [0.0, 0.0, 0.0])
        shares = []
        for trade in (False, True):
            for flex in (False, True):
                item, _ = m.limits(model, np.array([2.0, 2.0]), np.array([2.0, 2.0]), 0, trade, flex)
                shares.append(item["fraction"])
        np.testing.assert_allclose(shares, [0, 0.25, 0.5, 0.75], atol=1e-9)

    def test_advance(self):
        model = m.origin.Origin([5.0, 1.0], [4.0, 4.0], [0.0, 0.0], [0.0, 0.0, 0.0])
        for h, expected in [(0, None), (1, 1.0)]:
            item, _ = m.limits(model, np.array([2.0, 2.0]), np.ones(2), h, False, False)
            self.assertEqual(item["fraction"], expected)

    def test_variable_demand(self):
        rng = np.random.default_rng(2026121605)
        for n in (3, 6):
            for _ in range(4):
                q, mn = rng.uniform(1.0, 5.0, (2, n))
                model = m.origin.Origin(q, mn, rng.uniform(0.0, 0.7, n), rng.uniform(0.3, 1.2, n + 1))
                b, s = rng.uniform(0.7, 3.0, (2, n))
                for trade in (False, True):
                    prev = None
                    for h in (0, 1):
                        limits = []
                        for flexible in [False, True]:
                            z, _ = m.limits(model, b, s, h, trade, flexible)
                            limits.append(z["fraction"])
                        if limits[0] is not None:
                            self.assertGreaterEqual(limits[1] + 1e-8, limits[0])
                        if prev is not None:
                            self.assertGreaterEqual(limits[1] + 1e-8, prev)
                        prev = limits[1]

    def test_registered(self):
        r = m.verify()
        self.assertEqual(r["designs"], 384)
        self.assertEqual(r["infeasible_at_zero"], 24)
        g = m.feed.subset(r["summary"], window="book", pattern="flexible")
        self.assertEqual(len(g), 6)
        self.assertLess(max(t["high"] for t in g if not t["imports_allowed"]), 0.304)
        self.assertEqual(m.feed.subset(g, imports_allowed=True, lag=1)[0]["all_six"], 8)
        self.assertFalse(r["actual_share_estimated"])
