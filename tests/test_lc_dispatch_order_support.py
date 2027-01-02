import unittest

import numpy as np
from scipy.optimize import brentq, linprog

from scripts.lc_evidence import dispatch_order_support as d


class TestOrderSupport(unittest.TestCase):
    def test_marginal_payments(self):
        # Differentiate a single lot with wages and the other decisions fixed.
        c, c0, c2 = 0.22, 0.21, 0.18
        x, y = 0.16, 0.15
        r, p2, r2, p3 = 0.51, 0.58, 0.59, 0.64
        R, S = 0.8, 0.78

        def net(t):
            a = 0.5 * d.ADJUST
            return np.array(
                [
                    -a * (t - c0) ** 2 - r * 0.25 * (0.75 * t + 0.25 * c0) / 0.99,
                    R * ((x + d.FIRST * (t - c)) / x) ** 0.10
                    - p2 * 0.75 * (0.75 * t + 0.25 * c0)
                    - r2 * 0.25 * (0.75 * c2 + 0.25 * t) / 0.99
                    - 0.02 * 0.09375 * t
                    - a * (c2 - t) ** 2,
                    S * ((y + d.SECOND * (t - c)) / y) ** 0.10
                    - p3 * 0.75 * (0.75 * c2 + 0.25 * t),
                ]
            )

        cost, g, l = d.buyer_return(c, c0, r, c2, 0.1 * R / x, p2, r2, 0.1 * S / y, p3)
        h = 1.0e-6
        np.testing.assert_allclose(
            (net(c + h) - net(c - h)) / (2 * h), [-cost, g, l], atol=1e-9, rtol=0
        )

    def test_both_receipt_regimes(self):
        def value(x):
            def revenue(f):
                return (0.8 * f**0.15 * x**0.1) ** 2.5

            f = brentq(
                lambda u: 0.15 * revenue(u) - (0.4 + 1.7 * max(u - 0.075, 0)) * u,
                1.0e-8,
                2.0,
            )
            return 0.1 * revenue(f) / x, f

        old = 0.13
        u, _ = value(old)
        x = np.geomspace(0.001, 2.0, 32)
        y, f = np.asarray([value(xx) for xx in x]).T
        self.assertLess(f.min(), 0.075)
        self.assertGreater(f.max(), 0.075)
        self.assertTrue((d.use_floor(u, old, x) <= y + 1.0e-11).all())

    def test_later_order_relaxation(self):
        old = 0.12
        for c in (0.0, 0.08, 0.3):
            for point in (0.4, 2.4):
                lb = d.continuation_floor(c, old, 0.62, point, 1.05)
                self.assertLessEqual(lb, 0)
                if point == 2.4:
                    self.assertLess(lb, 0.0)
                orders = np.geomspace(1.0e-6, 10.0, 300)
                later = d.use_floor(0.62, old, d.FIRST * orders + d.SECOND * c)
                cost = d.ADJUST * orders + np.minimum(
                    0.0, 1.05 * (d.SECOND * later - 0.1875 * point)
                )
                self.assertLessEqual(lb, cost.min() + 1e-12)

    def test_identical_weights_required(self):
        g = np.array([0.05, 0.28])
        spot = np.array([0.85, 1.08])
        value = d.joint_margin(g, spot, 1.0, 0.10)
        self.assertGreater(value, 0.0)
        self.assertLess(g.min(), 0.10)
        self.assertGreater(spot.max(), 1.0)
        res = linprog(g, A_ub=[-spot], b_ub=[-1.0], A_eq=[[1.0, 1.0]], b_eq=[1.0])
        self.assertTrue(res.success)
        self.assertAlmostEqual(res.fun - 0.10, float(value))
        self.assertLess(d.joint_margin(g, spot[::-1], 1.0, 0.1), 0.0)

    def test_distinct_parents(self):
        g = [[0.04, 0.12], [0.2, 0.1]]
        p = [[1.0, 0.95], [0.95, 1.0]]
        z = d.joint_margin(g, p, [1.0, 1.0], [0.03, 0.12], price_pad=0.002)
        np.testing.assert_allclose(z, [0.008, -0.022])

    def test_invalid_data(self):
        with self.assertRaises(ValueError):
            d.joint_margin([0.1, 0.2], [0.1], 0.1, 0.1)
        with self.assertRaises(ValueError):
            d.joint_margin([0.1], [0.1], 0.1, 0.1, multiplier=-1)
        with self.assertRaises(ValueError):
            d.use_floor(0.2, 0.1, 0)
        with self.assertRaises(ValueError):
            d.continuation_floor(0.1, 0.2, 0.3, 0.4, -0.1)
        with self.assertRaises(ValueError):
            d.buyer_return(0, 0.1, 0.2, -0.2, 0.1, 0.5, 0.3, 0.3, 0.4)


if __name__ == "__main__":
    unittest.main()
