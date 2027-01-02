"""Public synthetic checks for the same-opening dispatch screen."""

import unittest

import numpy as np
from scipy.optimize import brentq

from scripts.lc_evidence import dispatch_linked_orders as orders


class Link(unittest.TestCase):
    def test_cross_month_title(self):
        contracts = np.random.default_rng(104).uniform(0.1, 1.0, (5, 8))
        paid = 0.09375 * contracts[:, 1:-1]
        due = 0.75 * contracts[:, 1:-1] + 0.25 * contracts[:, :-2]
        reserve = 0.25 * (0.75 * contracts[:, 2:] + 0.25 * contracts[:, 1:-1]) / 0.99
        X = due - paid + 0.99 * 0.09375 * contracts[:, :-2]
        B = paid + reserve / 2
        estimate = orders.next_pickup(B[:, :-1], B[:, 1:], X[:, 1:])
        np.testing.assert_allclose(estimate[:, :-1], X[:, 2:], atol=1e-14, rtol=0)
        self.assertLess(orders.next_pickup(0, 0, 1), 0)

    def test_shift_all_batches(self):
        pickup, paid, reserve, production = orders.shifted_lot([0, 1])
        np.testing.assert_allclose(pickup[1], [0, -0.65625, 0.3134375, 0.3428125])
        for flow in (pickup, paid, reserve, production):
            np.testing.assert_allclose(flow.sum(axis=1), 0.0, atol=1e-14)
            np.testing.assert_array_equal(flow[0], 0.0)
        self.assertAlmostEqual(production[1, -1], 0.1875)
        self.assertAlmostEqual(paid[1, -1] + reserve[1, -1], 0.0)
        np.testing.assert_allclose(
            orders.signed_changes(pickup[:, 1:] + 0.3, 0.3),
            [[0, 0, 0], [-1, 1, 0]],
            atol=1e-14,
        )

    def test_movement_stays_on_one_history(self):
        entry = np.zeros((3, 2, 2))
        exit = np.zeros_like(entry)
        entry[1] = 0.25
        exit[1] = 0.75
        exit[2] = [[1, 0], [0, 1]]
        gaps = orders.horizon_gap(np.ones((2, 2)), entry, exit)
        np.testing.assert_allclose(gaps, [[1, 1], [0, 0], [0, 0]])

    def test_same_quantity_in_both_months(self):
        # Synthetic points satisfying the cap. Do not mix different branches.
        rng = np.random.default_rng(170)
        n = 300
        stock = 0.2
        q, s, v, j = rng.uniform(
            [[0.8], [0.16], [1.05], [0.9]], [[0.95], [0.25], [1.10], [1.2]], (4, n)
        )
        x0, g0 = 0.4, 1.0
        for cap in (0, 0.03):
            xmin, fmax = orders.joint_use_limits(
                stock, 0.8, 0.16, 0.25, 1.05, 1.2, x0, g0, cap
            )
            actual_change = cap - rng.random(n) * 0.01
            x = x0 + (v * q + (0.99 - j) * s - g0 - actual_change) / orders.ETA
            f = q + 0.99 * stock - s - x
            self.assertTrue(np.all(x >= xmin) and np.all(f <= fmax))

    def test_direct_ces_and_worker(self):
        # Independent scalar root for CES revenue share at the computed floor.
        d, x, q, o, a, k, bill = 0.13, 0.08, 0.18, 0.32, 1.5, 1.8, 0.035
        price = orders.minimum_spot(d, x, q, o, a, k, 1.2, 0.11, bill)
        R = (price + 1.2 * (d - 0.11)) * d / 0.15

        def allocation(t):
            w = a * ((1 - o) / (1 - t)) ** 2
            n = 0.6 * R / w
            y = k * n**0.6 * d**0.15 * x**0.1
            return w, n, y

        t = brentq(
            lambda t: t - o * np.sqrt(allocation(t)[2] / R), 0.0, 0.999999, xtol=1e-14
        )
        w, n, _ = allocation(t)
        Y = R / t
        self.assertAlmostEqual(Y - w / ((Y - R) / w + n + q / 5), bill, places=11)
        self.assertGreater(
            price, orders.minimum_spot(d * 1.01, x, q, o, a, k, 1.2, 0.11, bill)
        )
        self.assertLess(
            price, orders.minimum_spot(d, x * 1.01, q, o, a, k, 1.2, 0.11, bill)
        )

    def test_invalid(self):
        with self.assertRaises(ValueError):
            orders.joint_use_limits(0.1, 1, 0.1, 0.2, 0.4, 1.0, 0.3, 1.0)
        with self.assertRaises(ValueError):
            orders.minimum_spot(0.2, 0.0, 0.2, 0.5, 1.0, 1.0, 0.0, 0.1)
        with self.assertRaises(ValueError):
            orders.next_pickup(1, 1, np.nan)
        with self.assertRaises(ValueError):
            orders.shifted_lot(-1)
        with self.assertRaises(ValueError):
            orders.signed_changes(0.0, 0.0)
        with self.assertRaises(ValueError):
            orders.horizon_gap([[1]], [[1]], [[1]])
