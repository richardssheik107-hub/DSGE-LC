"""Small closed-form checks and portable simulation receipts."""

import unittest

import numpy as np

from scripts.lc_evidence import finite_score as f
from scripts.lc_evidence import recovery as r
from scripts.lc_evidence.finite_kernels import T, nodes


class RecoveryChecks(unittest.TestCase):
    def test_sign_fourth_moment(self):
        # Unit loading on one sign has nonzero Gaussian information but no score variance.
        A = np.eye(2)
        G, V, _, _ = f.information(A, [np.diag([2.0, 0]), np.diag([0, 2.0])], 1)
        np.testing.assert_allclose(G, 2 * A)
        np.testing.assert_allclose(V, np.diag([0.0, 2.0]))
        # One sign plus one Gaussian, both independent: var((e+n)^2)=6.
        a = np.ones((1, 2))
        G, V, _, _ = f.information(a, [np.array([[4.0]])], 1)
        self.assertAlmostEqual(G[0, 0], 2)
        self.assertAlmostEqual(V[0, 0], 1.5)

    def test_irregular_difference_mask(self):
        e = np.zeros((T, 4, 4))
        e[:, 0, 0] = 0.5 ** np.arange(T)
        v = f.raw_load(e)
        np.testing.assert_allclose(v[0, :, 0], e[:, 0, 0])
        np.testing.assert_allclose(v[0, 0, 4 : 4 * T], 0)
        a = f.observed(v)
        self.assertEqual(a.shape, (116, 8 * T))
        self.assertEqual(len(a[f.view("M_known")]), 27)
        for k, m in enumerate(f.WINDOW):
            if m in f.PLAN["unobserved_cost_levels"]:
                self.assertFalse(f.DATES["M"][:, k].any())
        np.testing.assert_allclose(a[f.view("M_known"), 4 * T : 5 * T], f.DATES["M"] * 0.5 * 0.005)
        self.assertEqual(len(list(nodes())), 116)

    def test_criterion_without_inverse(self):
        A = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 1.0]])
        Y = np.array([[1.0, 3.0, 2.0], [2.0, 1.0, -1.0]])
        v, W, c = f.criterion(A, Y)
        C = A @ A.T
        self.assertAlmostEqual(f.exact_gap(W, c, A), 0.0)
        np.testing.assert_allclose(
            v, [(np.linalg.slogdet(C)[1] + y @ np.linalg.solve(C, y)) / 2 for y in Y.T]
        )
        self.assertGreater(f.exact_gap(W, c, 2 * A), 0.0)

    def test_preserve_all_truths(self):
        d = r.verify()
        self.assertFalse(d["unconditional_moments"])
        self.assertEqual(d["sample_per_truth"], 512)
        self.assertTrue(all(z["n"] == 512 for z in d["recovery"]))
        self.assertEqual(len(d["population_minima"]), 32)
        self.assertEqual(len(d["paired"]), 24)
        for z in d["paired"]:
            self.assertAlmostEqual(z["gain"], (z["wins"] - z["losses"]) / z["n"], places=6)
