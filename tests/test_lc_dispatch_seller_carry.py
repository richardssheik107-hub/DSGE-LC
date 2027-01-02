import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import dispatch_seller_carry as d


class TestSellerCarry(unittest.TestCase):
    def test_producer_holds_short_and_stock(self):
        probs = np.array([0.3, 0.7])
        cash = np.array([0.93, 1.04])
        q = probs.sum()
        F = 1.02
        stock = np.array([0.02, 0.05])
        urgent = np.array([0.07, 0.04])
        old = 0.026
        fee = np.array([0.01, 0.0])
        burden = probs @ (0.99 * (cash + fee + 0.75 * urgent) + 2 * (stock - old))
        y = d.composite(stock, urgent, fee, 2.0)
        k = d.required_value(burden, old, 2.0, q, F)
        self.assertAlmostEqual(probs @ y - k, 0.99 * (F - probs @ cash))
        self.assertGreater(probs @ y, k)
        self.assertLess(
            d.required_value(burden, old, 2.0, q, F, equation_pad=1e-8, price_pad=1e-8),
            k,
        )

    def test_binding_borrowing_is_no_escape(self):
        lo = d.required_value(0.8, 0.04, 1.5, 0.99, 0.6)
        self.assertGreater(d.required_value(0.8, 0.04, 1.5, 0.95, 0.6), lo)

    def test_same_physical_support(self):
        # Separate maxima at f=1 and I=1 would incorrectly allow this.
        self.assertTrue(np.isinf(d.physical_floor(1.08, 1.0, 0.1, 1.0, 1.0)))
        for trigger in (-0.04, 0.1, 0.8, 2.0):
            for actual in (0.05, 0.5, 0.97):
                u = 0.25 * max(1 - actual - trigger, 0.0)
                val = d.composite(actual, u, 0.02, 1.0)
                self.assertAlmostEqual(
                    d.physical_floor(val, 1.0, trigger, 1.0, 1.0, receipt_cap=0.02),
                    actual,
                )

    def test_plan_floor(self):
        weight = np.array([0.3, 0.7])
        stock = np.array([0.1, 0.15])
        shipments = np.array([0.31, 0.2])
        i = 0.1
        due = 0.21
        reserve = 0.03
        output = stock + shipments - 0.99 * i + 0.75 * due + reserve
        urgency = 0.8 * np.maximum(0.25 * (shipments + 0.75 * due) - 0.99 * i, 0.0)
        burden = weight @ (0.99 * (0.75 + 0.75 * urgency) + 4 * (stock - i))
        result = d.planned_floor(
            burden, i, 4.0, 1.0, 0.75, 0.8, weight @ output, due, reserve
        )
        self.assertGreater(result, 0)
        self.assertLessEqual(result, weight @ stock)
        self.assertLess(
            d.planned_floor(
                burden,
                i,
                4.0,
                1.0,
                0.75,
                0.8,
                weight @ output,
                due,
                reserve,
                mean_receipt_cap=0.02,
            ),
            result,
        )

    def test_two_support_points(self):
        self.assertAlmostEqual(
            d.maximum_at_plan([0.1, 0.2, 0.3, 0.3], [2.0, 4.0, 3.0, 2.0], 0.25), 3.5
        )
        self.assertEqual(d.maximum_at_plan([1.0, 1.0], [1.0, 3.0], 1.0), 3.0)
        self.assertTrue(np.isneginf(d.maximum_at_plan([1.0, 1.0], [1.0, 3.0], 2.0)))
        rng = np.random.default_rng(1035)
        q = rng.uniform(0.1, 0.4, (12, 8))
        v = rng.normal(size=q.shape)
        plan = q.mean(axis=1)
        actual = d.maximum_at_plan(q, v, plan, 0.005)
        for x, y, p, a in zip(q, v, plan, actual, strict=True):
            sol = linprog(
                -y,
                A_ub=[x, -x],
                b_ub=[p + 0.005, 0.005 - p],
                A_eq=[np.ones(8)],
                b_eq=[1.0],
                method="highs",
            )
            self.assertTrue(sol.success)
            self.assertAlmostEqual(a, -sol.fun, places=10)

    def test_rejects_wrong_regime(self):
        with self.assertRaises(ValueError):
            d.required_value(0.7, 0.0, 1.0, 1.0, 0.7)
        with self.assertRaises(ValueError):
            d.planned_floor(0.8, 0.01, 1.0, 1.0, 0.8, 1.0, 0.35, 0.5, 0.01)
        with self.assertRaises(ValueError):
            d.physical_floor(1.0, 1.0, 1.0, 0.1, 1.0)
        with self.assertRaises(ValueError):
            d.maximum_at_plan([1.0, 2.0], [0.0], 1.5)
        with self.assertRaises(ValueError):
            d.maximum_at_plan([1.0], [np.nan], 1.0)
