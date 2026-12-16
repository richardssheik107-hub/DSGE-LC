import unittest

from scripts.lc_evidence import rates


class RateTests(unittest.TestCase):
    def test_compounding(self):
        for n in (3, 6, 12):
            r = rates.gross(2, n, "annual_effective")
            self.assertAlmostEqual(rates.equivalent(1.0, r, n), 1.02 ** (-1 / 12))
        self.assertAlmostEqual(rates.gross(2, 3, "simple_prorata"), 1.005)
        self.assertGreater(rates.equivalent(1.05, 1.01, 3), 1.0)

    def test_publication_mask(self):
        v = rates.cpi()
        self.assertIsNone(rates.deflation("realized", "2025-07", 3, "2025-07-31", v)[0])
        a = rates.deflation("lag12", "2025-07", 3, "2025-07-31", v)
        self.assertEqual(a[1], "2025-06")
        self.assertLess(a[2], "2025-07-31")
        with self.assertRaises(ValueError):
            rates.deflation("lag12", "2025-07", 3, a[2], v)

    def test_limits(self):
        self.assertIsNone(rates.critical_beta(0.02, 14, 50))
        beta = rates.critical_beta(0.008, 14, 80)
        self.assertAlmostEqual(rates.ceiling(beta, 14, 80), 0.008)
        self.assertLess(rates.ceiling(beta, 17, 80), 0.008)
        self.assertGreater(rates.ceiling(beta, 14, 75), 0.008)

    def test_annual_hash(self):
        z = rates.verify()
        self.assertEqual(z["unique_weekend_dates"], 21)
        self.assertEqual(len(z["examples"]), 20)
        self.assertAlmostEqual(z["synthetic_annual_rate_pct"], 100 * (0.99**-12 - 1))
        self.assertEqual({s["n"] for s in z["designs"]}, {23, 29, 32, 35})
