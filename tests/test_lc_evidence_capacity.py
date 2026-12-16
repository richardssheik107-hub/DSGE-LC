import unittest

import numpy as np

from scripts.lc_evidence import capacity as c


class CapacityEvidence(unittest.TestCase):
    def test_maturity_and_free_completions(self):
        for g in [[], [0.45, 0.8], [0.25, 0.5, 0.75]]:
            for a in [1, 0.97]:
                A = c.cohort(9, g, a)
                v = np.arange(1, len(A.T) + 1.0)
                np.testing.assert_allclose(A @ v, c.direct_paths(v, 9, g, a))
                np.testing.assert_allclose(A[1:, 0], a * A[:-1, 0])
                self.assertTrue(np.all(A[1:] >= a * A[:-1] - 1e-14))

    def test_no_ramp_sharp_bound(self):
        y = np.array([10.0, 9.0, 8.0])
        m, _, _, _ = c.minimize_error(0.5 * y, y, y, 1, [])
        self.assertAlmostEqual(m["error"], 1 / 9)
        self.assertAlmostEqual(m["least_decay"], 1 / 9)
        m, _, _, _ = c.minimize_error(y, y, y, 1, [])
        self.assertAlmostEqual(m["error"], 0.25)
        self.assertAlmostEqual(m["floor"], 0.25)

    def test_ramp_persists_beyond_first_period(self):
        # A half-productive initial cohort can double; a tripling leaves forced further growth.
        y = np.array([1.0, 2.0, 2.0])
        self.assertAlmostEqual(c.minimize_error(y * 0.5, y, y, 1, [0.5])[0]["error"], 0.0)
        y[1:] = 3
        r, k, _, _ = c.minimize_error(y * 0.5, y, y, 1, [0.5])
        # K2 >= 2 K1 - 2 K0, tight if the entire initial stock was ramping.
        self.assertAlmostEqual(r["error"], 1 / 11)
        self.assertEqual(r["floor"], 0)
        self.assertTrue(np.all(k >= y * 0.5 - 1e-8))
        with self.assertRaises(ValueError):
            c.cohort(6, [0.8, 0.2], 1)

    def test_simultaneous_counterexample(self):
        # Aggregate is flat. One route grows; nonnegative recycling K cannot shrink to compensate.
        table = []
        for v in (10, 20):
            table.append(
                {
                    "total_t": 50,
                    "sc_t": v,
                    "mica_t": 10,
                    "salt_t": 10,
                    "recycle_t": 30 - v,
                    "util_pct": 50,
                    "sc_pct": 50,
                    "mica_pct": 50,
                    "salt_pct": 50,
                    "month": "2024-01" if v == 10 else "2024-02",
                }
            )
        bound = c.residual_bound(table, "monthly", 1)
        e, _, _ = c.joint_fit(table, "monthly", 1, [])
        self.assertGreater(bound["residual_minimum"], 0)
        # The residual bound ignores non-shrinkage of the two other routes.
        # For the tighter restriction, K_all - K_sc cannot fall either.
        self.assertGreater(e, bound["residual_minimum"])
        lo, hi = (50 + 20) / 0.505, (50 + 10) / 0.495
        self.assertAlmostEqual(e, (lo - hi) / (lo + hi))

    def test_saved_certificate(self):
        s = c.verify()
        self.assertEqual(s["programs"], 600)
        self.assertEqual(sum(r["programs"] for r in s["simultaneous"].values()), 150)
        self.assertEqual(
            s["simultaneous"]["latest/monthly"]["months_at_residual_bound"], ["2023-10", "2024-02"]
        )
        self.assertLess(s["joint_max_gap"], c.TOL)
