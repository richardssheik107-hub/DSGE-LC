import unittest

import numpy as np

from scripts.lc_evidence.compact_market import Policy, Specification
from scripts.lc_evidence.compact_recovery import draw, moments, theory, triangle
from scripts.lc_evidence.compact_shared import expectation, matrices, sample


class TestCompactRecovery(unittest.TestCase):
    def setUp(self):
        self.policy = Policy(Specification())

    def test_inherited_observation_covariance(self):
        # Same four measurements, two covariance recursions.
        actual = expectation(self.policy, 4)
        reference = theory(self.policy, "delta")
        np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-14)

    def test_same_date_same_code(self):
        now, lag = matrices(6)
        lag_one = lag @ now.T
        self.assertEqual(lag_one[4, 5], -1)
        self.assertEqual(lag_one[4, 4], 0)
        self.assertEqual(lag_one[0, 3], 1)
        self.assertEqual((now @ now.T)[0, 3], -1)
        # The intermediate F2 appears with opposite signs in consecutive legs.
        np.testing.assert_array_equal(lag[4] + now[5], np.zeros(6))

    def test_gap(self):
        states, errors = draw(self.policy, 3, 22, 738)
        self.assertEqual(states.shape, (3, 24, 7))
        first = moments(self.policy, "delta", states, errors, 0.0)
        self.assertEqual(first.shape, (3, 42))
        # Missing change is not a missing level. Month 8 enters the following ratio.
        new = states.copy()
        new[:, 9, 0] += 0.1
        second = moments(self.policy, "delta", new, errors, 0.0)
        self.assertGreater(np.max(abs(first - second)), 1e-9)

    def test_recovery_centering(self):
        states, errors = draw(self.policy, 7, 22, 314)
        plain = moments(self.policy, "delta", states, errors, 0.0)
        shared = sample(self.policy, states, np.zeros((7, 24, 6)))
        a, b = matrices(6)
        shared[:, 0] += 0.01**2 * (a @ a.T + b @ b.T)
        shared[:, 1] += 0.01**2 * (b @ a.T)
        np.testing.assert_allclose(
            triangle(shared[:, :, :4, :4]), plain, rtol=0, atol=1e-14
        )


if __name__ == "__main__":
    unittest.main()
