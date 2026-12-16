import unittest

import numpy as np

from scripts.lc_evidence import span


class SpanTests(unittest.TestCase):
    def test_cannot_repair_a_perpendicular_difference_with_size(self):
        a = np.array([[1.0, 0.0], [1.0, 0.0]])
        r = np.array([[3.0, 0.0], [0.0, 4.0]])
        # y0-y1=10 and a variance of 25 in that direction.
        for level in [0, 2000]:
            y = np.array([2.0 + level, -8.0 + level])
            for coefficient in [1.0, 10.0, 0.01]:
                result = span.project(y, a * coefficient, r)
                self.assertEqual(result["restrictions"], 1)
                self.assertAlmostEqual(result["energy"], 4.0)
                self.assertAlmostEqual(result["rms"], 2.0)

    def test_zero_restrictions_have_no_rms(self):
        v = span.project(np.ones(2), np.eye(2), np.eye(2))
        self.assertEqual(v["restrictions"], 0)
        self.assertIsNone(v["rms"])

    def test_expected_energy_under_signs(self):
        a = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
        r = np.diag([0.4, 0.8, 0.05])
        obs = [span.project(a[:, 0] + s * np.sqrt(3) * v, a, r)["energy"] for v in r.T for s in (1, -1)]
        self.assertAlmostEqual(np.mean(obs), 2.0)

    def test_ledger(self):
        r = span.verify()
        z = next(t for t in r["cases"] if t["panel"] == "PQBM" and t["case"] == "reference")
        self.assertEqual(z["n"], 116)
        self.assertLessEqual(z["rank"], 105)
        self.assertEqual(r["unstable_rank_count"], len(r["cutoff_sensitive"]))
        self.assertTrue(z["rank_stable"])
        self.assertGreaterEqual(r["two_method_checks"], 99)
        self.assertFalse(r["released_real_paths"])
