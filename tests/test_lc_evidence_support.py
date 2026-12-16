import unittest

import numpy as np

from scripts.lc_evidence import support
from scripts.lc_evidence import support_math as sm


class FiniteSupportTests(unittest.TestCase):
    def test_known_dual_certificate(self):
        record, w = sm.certify(
            np.array([7.0, -3.0]), np.array([[1.0], [-2.0]]), np.eye(2) * 0.5, np.array([0, 0])
        )
        # An arbitrary common level cancels. The difference needs (10 - 3) / (2 x 0.5).
        self.assertAlmostEqual(record["lower"], 7.0)
        self.assertAlmostEqual(record["upper"], 7.0)
        np.testing.assert_allclose(w, [1.0, -1.0], atol=1.0e-10)

    def test_levels_not_independent_changes(self):
        R = np.diff(np.eye(4), axis=0)
        y = np.ones(3)
        K = np.zeros((3, 1))
        s, _ = sm.envelope(y, K, R)
        self.assertAlmostEqual(s["worst"], 0.5)
        r, _ = sm.certify(y, K, R, [])
        self.assertAlmostEqual(r["lower"], 1.5)
        r, _ = sm.certify(y, K, R, np.zeros(3, dtype=int))
        self.assertAlmostEqual(r["upper"], 0.0)

    def test_zero_does_not_prove_sign_path(self):
        # u=0.1 would fit this relaxation. It is not a drawing from {-1,1}.
        s, _ = sm.certify(np.array([0.1]), np.ones((1, 1)), np.eye(1), [])
        self.assertAlmostEqual(s["upper"], 0.0)

    def test_schedule(self):
        s, t = sm.labels()
        self.assertEqual(len(t), 116)
        np.testing.assert_array_equal(t[s == "B"], np.arange(13, 34))
        self.assertEqual(
            list(t[s == "M"]), [v for v in range(1, 35) if v not in {2, 3, 14, 15, 16, 26, 27}]
        )

    def test_portable_record(self):
        r = support.verify()
        self.assertFalse(r["estimated"] or r["economic_law_changed"] or r["recovered_actual_shocks"])
        self.assertEqual(r["paired_days_to_expiry"], [21, 38])
        for k, s in r["channels"].items():
            fixed = next(t for t in r["baseline"] if t["panel"] == k and t["mode"] == "fixed")
            self.assertGreaterEqual(fixed["upper"] + 1e-6, s["fixed"]["worst"])
            self.assertGreaterEqual(s["outside_grid_range"][1], s["fixed"]["outside_box"])
            self.assertLessEqual(s["outside_grid_range"][0], s["fixed"]["outside_box"])
