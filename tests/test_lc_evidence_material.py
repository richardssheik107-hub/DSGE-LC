import unittest

import numpy as np

from scripts.lc_evidence import material as mat


class Material(unittest.TestCase):
    def test_origin_unrestricted_later(self):
        q = np.array([1.0, 1.0, 1.0])
        d = np.full(3, 2.0)
        u = np.array([2.0, np.inf, np.inf, np.inf])
        z = mat.bounds(q, d, u, 1.0)
        self.assertEqual(z["first"], 3)
        self.assertEqual(z["initial_floor"], 3.0)
        self.assertAlmostEqual(z["upper"], 5 / 6)
        self.assertTrue(z["constant"])
        self.assertAlmostEqual(z["discard_only"], 1 / 6)
        self.assertLess(mat.verify_bounds(q, d, u, 1, z)[0], 1e-10)
        z = mat.bounds(q, d, u, 0.9)
        self.assertEqual(z["first"], 2)
        self.assertAlmostEqual(z["initial_floor"], sum(0.9**-i for i in (1, 2, 3)))

    def test_binding_subinterval(self):
        q = np.array([1.0, 2.0])
        d = np.array([2.0, 2.0])
        u = np.zeros(3)
        z = mat.bounds(q, d, u, 1)
        self.assertEqual(z["tight_lower"], (1, 2))
        self.assertEqual(z["tight_upper"], (0, 1))
        self.assertFalse(z["constant"])
        self.assertTrue(z["variable"])
        self.assertAlmostEqual(z["fraction_half_width"], 0.25)
        self.assertAlmostEqual(z["symmetric_discrepancy"], 0.5)
        mat.verify_bounds(q, d, u, 1, z)
        z = mat.bounds(q, d, [1.0, 0.0, 0.0], 1.0)
        self.assertTrue(z["full"])

    def test_excess_infeasible_even_variable(self):
        z = mat.bounds([2.0], [1.0], [8.0, 0.0], 1.0)
        self.assertIsNone(z["discard_only"])
        self.assertFalse(z["variable"])
        self.assertEqual(z["symmetric_discrepancy"], 1.0)
        mat.verify_bounds([2.0], [1.0], [8.0, 0.0], 1.0, z)

    def test_generated_intervals(self):
        rng = np.random.default_rng(7708)
        for _ in range(18):
            n = int(rng.integers(1, 12))
            a = rng.uniform(0.7, 1)
            q, d = rng.uniform(0.2, 2.5, (2, n))
            u = rng.uniform(0, 4, n + 1)
            u[rng.random(n + 1) > 0.7] = 0
            z = mat.bounds(q, d, u, a)
            self.assertLess(mat.verify_bounds(q, d, u, a, z)[0], 1e-8)

    def test_rank(self):
        self.assertEqual(mat.observation_rank(26, 0.99)["additional_rank"], 0)
        with self.assertRaises(ValueError):
            mat.bounds([1], [0], [1, 1], 1)

    def test_receipt(self):
        z = mat.verify()
        self.assertEqual(z["LPs"], 768)
        self.assertFalse(z["physical_imports_added_to_model"])
        self.assertFalse(z["independent_demand_measurement"])
