import unittest

import numpy as np

from scripts.lc_evidence.continuation_audit import energy_parts, local_release


class Attribution(unittest.TestCase):
    def test_score_decomposition_and_interchange(self):
        rng = np.random.default_rng(9)
        a, b, y = rng.normal(size=(12, 4)), rng.normal(size=(31, 4)), rng.normal(size=4)
        parts = energy_parts(a, b, y)
        self.assertAlmostEqual(parts[2] + parts[3], parts[1] - parts[0])
        np.testing.assert_allclose(parts[2:], -energy_parts(b, a, y)[2:])
        self.assertAlmostEqual(energy_parts(a, a + 2, y)[3], 0.0)
        self.assertAlmostEqual(energy_parts(a, b - b.mean(0) + a.mean(0), y)[2], 0.0)
        with self.assertRaises(ValueError):
            energy_parts(a, np.full_like(b, np.nan), y)

    def test_direct_system(self):
        rng = np.random.default_rng(613)
        j = (
            np.broadcast_to(np.eye(2), (3, 16, 2, 2)).copy() * 2
            + rng.normal(size=(3, 16, 2, 2)) * 0.05
        )
        grad = rng.uniform(size=(3, 16, 2))
        deriv = rng.normal(size=grad.shape)
        k = 0.8
        dh, dp, v, _ = local_release(j, grad, deriv, k)
        for i in range(len(j)):
            matrix = np.eye(33)
            matrix[-1, :32:2] = -1.0 / 16
            matrix[:32, -1] = -k
            for f in range(16):
                u = slice(2 * f, 2 * f + 2)
                matrix[u, u] = j[i, f]
            sol = np.linalg.solve(matrix, np.r_[grad[i].ravel(), 0.0])
            self.assertAlmostEqual(sol[-1], dh[i])
            np.testing.assert_allclose(sol[:-1], v[i].ravel())
            self.assertAlmostEqual(
                dp[i], sol[:-1] @ deriv[i].ravel() / 16 - k * sol[-1]
            )

    def test_feedback_failure(self):
        with self.assertRaises(ArithmeticError):
            local_release(np.eye(2)[None], np.ones((1, 2)), np.ones((1, 2)), 1.0)
