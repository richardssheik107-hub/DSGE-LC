import unittest

import numpy as np

from scripts.lc_evidence import recover_pair as pair


class HistoriesTests(unittest.TestCase):
    def test_measurements(self):
        a = np.arange(35, dtype=float).reshape(-1, 1)
        measured = pair.measure(a, 2 * a, 3 * a, 4 * a)
        np.testing.assert_allclose(measured[:34], 1.0)
        np.testing.assert_allclose(measured[34:68], 2.0)
        np.testing.assert_allclose(measured[68:89], a[13:34] * 3)
        np.testing.assert_allclose(measured[89:], 4.5)

    def test_same_recovery_samples(self):
        x = np.array([[0.75, 0.01], [0.5, 0.01], [0.75, 0.01], [0.75, 0.01]])
        y = x.copy()
        y[1] = [0.75, 0.01]
        z = pair.comparisons(x, y)
        self.assertEqual(z["entered"], 1)
        self.assertEqual(z["same_parameters"], 3)
        self.assertEqual(z["joint_difference"], 0.25)
        v = pair.verify()
        self.assertEqual(len({seed for group in v["noise_seeds"] for seed in group}), 4)
        self.assertEqual(v["masks"], {"P": 34, "Q": 34, "B": 21, "M": 27})
        self.assertFalse(v["uses_real_observations"] or v["nonlinear_likelihood_optimized"])
