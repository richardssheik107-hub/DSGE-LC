import unittest

import numpy as np

from scripts.lc_evidence import investment as i


class StationaryScreen(unittest.TestCase):
    def test_linear_and_cost_slope(self):
        for L in [1, 3, 11]:
            a, b, c = i.average_and_marginal(0.2, 3, 0, 0, L, 0.96)
            self.assertEqual((a, b, c), (3, 3, 0))
            a, b, c = i.average_and_marginal(2, 0.2, 0.5, 0.1, L, 0.96)
            self.assertAlmostEqual(b - 0.2 - 1 - 0.2 * (L - 1), 0.2 * sum(0.96**k for k in range(1, L)))
            self.assertGreater(b, a)
            self.assertGreater(2 * a, b)

    def test_boundary_and_service(self):
        d, t = i.service(1, (), 0.05)
        self.assertAlmostEqual(d, 20)
        self.assertAlmostEqual(t, 0.99 / (1 - 0.99 * 0.95))
        self.assertAlmostEqual(i.life(0.75, [0.4, 0.8]), 0.4 + 0.75 * 0.8 + 0.75**2 / 0.25)
        self.assertTrue(i.spread_screen(1, 1, 0.2, 0.2, 6, 5, 2)["no_positive_constant_cost_possible"])

    def test_spectrum(self):
        beta = 0.99
        bound = i.curvature(2, beta, 1, 0.5)
        self.assertAlmostEqual(bound["omega_over_chi_limit"], 1 / (2 * np.sqrt(beta)))
        for L in [3, 10, 17]:
            r = i.curvature(L, beta, 0.20, 0.05)
            ages = np.abs(np.arange(90)[:, None] - np.arange(90)[None, :])
            h = np.where(ages == 0, 0.2, np.where(ages < L, 0.05 * beta ** (0.5 * ages), 0.0))
            self.assertGreaterEqual(np.linalg.eigvalsh(h).min() + 1e-8, r["margin"])
            self.assertEqual(r["discounted_construction_psd"], L == 3)

    def test_all_rows_and_numerical_scope(self):
        r = i.verify()
        self.assertEqual(r["screens"], 2160)
        self.assertFalse(r["defaults_modified"])
        self.assertGreater(r["anchor_recheck"]["marginal_over_average"], 1)
        for row in r["excluding_synthetic_lag"].values():
            self.assertLessEqual(row["entirely_excluded"] + row["partially_excluded"], row["combinations"])
