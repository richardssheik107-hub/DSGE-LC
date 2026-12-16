import itertools
import unittest

import numpy as np
from scipy.special import ndtr

from scripts.lc_evidence import sensitivity as study
from scripts.lc_evidence import separation as sep


class InformationTests(unittest.TestCase):
    def test_sign_enumeration(self):
        x = np.array([[1.0, 0.2, 0.4, 0.1], [0.2, -0.4, 0.0, 0.3]])
        v = np.array([[0.3, 0.4], [0.5, 0.7], [-0.2, 1.6]])
        points = np.array(list(itertools.product([-1.0, 1.0], repeat=2)))
        exact = np.cos(v @ x[:, :2] @ points.T).mean(axis=1) * np.exp(
            -0.5 * ((v @ x[:, 2:]) ** 2).sum(axis=1)
        )
        np.testing.assert_allclose(exact, sep.characteristic(v, x, 2), atol=1e-14)
        z = np.array([[1.0, 0.5], [0.15, 0.45], [0.8, 0.25]])
        np.testing.assert_allclose(
            sep.characteristic_loss(exact, z), ((z - exact[:, None]) ** 2 - z**2).sum(axis=0)
        )

    def test_bound_by_oracle(self):
        a = np.array([[1.0, -0.5, 0.25], [0.4, 0.2, 0.9]])
        b = a.copy()
        b[:, 0] = 0
        d, e = sep.lower(a, b, 1)
        self.assertAlmostEqual(e, ndtr(-d / 2))
        self.assertEqual(sep.lower(a, a, 1), (0.0, 0.5))
        b[1, 2] += 0.1
        with self.assertRaises(ValueError):
            sep.lower(a, b, 1)
        A = np.array([[0.1, 0.3, 1.0], [1.0, 1.0, 1.0]])[:1]
        B = np.array([[0.6, -0.8, 1.0]])
        _, lb = sep.lower(A, B, 2)
        exact = np.mean(
            [ndtr(-abs(-0.5 * s + 1.1 * t) / 2) for s, t in itertools.product([-1, 1], repeat=2)]
        )
        self.assertLess(lb, exact)

    def test_oracle_only_on_grid(self):
        obj = np.zeros((len(study.CANDIDATES), 2))
        fixed = study.fit_restricted(obj, (0.75, 0.01))
        self.assertEqual(set(study.fit_restricted(obj, (0.825, 0.009375))), {"cov"})
        np.testing.assert_allclose(fixed["rho_given"][:, 0], 0.75)
        np.testing.assert_allclose(fixed["sigma_given"][:, 1], 0.01)
        self.assertFalse(sep.disjoint([0.5, 0.006], [0.70, 0.01]))
        self.assertTrue(sep.disjoint([0.5, 0.006], [0.71, 0.01]))

    def test_record(self):
        z = study.verify()
        keep = [t for t in z["two_point"] if t["pair"] == "scale_alias"]
        self.assertEqual(len(keep), 2)
        self.assertEqual(keep[0]["mean_error_at_least"], keep[1]["mean_error_at_least"])
        self.assertFalse(z["estimation"])
        self.assertTrue(all(t["n"] == study.N for t in z["scores"]))
