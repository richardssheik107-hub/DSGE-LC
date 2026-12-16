import unittest
from math import log

import numpy as np

from scripts.lc_evidence import account as a


class Algebra(unittest.TestCase):
    def test_log_mean(self):
        for x, y in [(2.0, 2.0), (1.3, 0.7), (0.1, 0.1000000000000001)]:
            self.assertAlmostEqual(a.logarithmic(x, y), a.logarithmic(y, x))
            self.assertAlmostEqual(a.logarithmic(x, y) * (log(x) - log(y)), x - y)
        with self.assertRaises(ValueError):
            a.logarithmic(0, 1)

    def test_weight_and_adjustment(self):
        from scipy.optimize import brentq

        theta = 0.4
        prob = np.array([0.3, 0.1, 0.2, 0.4])
        sdf = np.array([0.9, 1.2, 0.95, 1.01])
        spot = np.array([4.0, 3.0, 4.3, 5.0])
        q = np.array([2.0, 1.7, 2.5, 1.9])
        nc = np.array([0.7, 0.9, 0.84, 0.74])
        old = 0.65
        for k in (0.0, 0.15, 1.0):
            # Solve the original procurement Euler equation, not the decomposition.
            def residual(c, k=k):
                flexible = q - c
                return k * (c - old) - prob @ (
                    sdf * (theta / (1 - theta) * spot * flexible / c - spot + k * (nc - c))
                )

            c = brentq(residual, 0.02, min(q))
            terms = a.orders(theta, k, c, old, sdf, spot, q, nc, prob)
            self.assertAlmostEqual(c, sum(terms[key] for key in a.RULES["orders"][1]), places=11)
            self.assertAlmostEqual(
                terms["next_use"] + terms["joint_weight"], theta * np.average(q, weights=prob * spot * sdf)
            )
            if k == 0:
                self.assertEqual(terms["current_adjust"] + terms["future_adjust"], 0.0)

    def test_pairing(self):
        rows = {(i, j): [i, j] for i in (-1, 1) for j in (-1, 1)}
        for pos in (0, 1):
            for _, x, y in a.match(rows, pos):
                self.assertEqual(x[pos] - y[pos], 2)
                self.assertEqual(x[1 - pos], y[1 - pos])
        with self.assertRaises(ValueError):
            a.match({(1,): 1}, 0)

    def test_frozen(self):
        info = a.verify()
        self.assertFalse(info["shock_history_fit"])
        self.assertFalse(info["policy_adjusted"])
        self.assertAlmostEqual(info["theta"], 0.4)
        self.assertLessEqual(info["means_max"], 1e-8)
