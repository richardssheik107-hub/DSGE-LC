import unittest

import numpy as np

from scripts.lc_evidence import response


class ResponsesTests(unittest.TestCase):
    def test_ramp_algebra(self):
        p = response.LAW
        w = response.capital_weights(9)
        k = p.construction_lag
        self.assertEqual(k, 3)
        np.testing.assert_array_equal(w[:k], 0.0)
        self.assertAlmostEqual(w[k], p.ramp_weights[0])
        self.assertAlmostEqual(w[k + 1], p.ramp_weights[1] * (1 - p.depreciation))
        self.assertAlmostEqual(w[k + 2], (1 - p.depreciation) ** 2)

    def test_error_term_uses_groups(self):
        x = np.zeros((response.G, response.N, 2, response.H))
        x[:, :, 0, 1:] = np.arange(response.G)[:, None, None] * 2.0
        plus, minus, base, d, se = response.integrate(x, 4)
        self.assertAlmostEqual(d[1], 1.5)
        self.assertAlmostEqual(se[1], np.std(np.arange(4), ddof=1) / 2)
        np.testing.assert_allclose(plus - base, d)
        np.testing.assert_allclose(minus - base, -d)
        self.assertIsNone(response.integrate(x, 1)[4])

    def test_complete_table(self):
        r = response.verify()
        self.assertEqual(r["exact_comparisons"], 304)
        self.assertLess(r["max_impact_gap"], response.TOL)
        self.assertFalse(r["actual_estimates"])
        for v in r["parts"].values():
            self.assertLess(v["checks"]["pipeline"], response.TOL)
            self.assertEqual(v["n"], 17664)
