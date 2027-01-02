"""Synthetic checks of linked pricing and pressure diagnostics."""

import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence.curve_shape import (
    anchored_rows,
    linked_revision,
    parallel_witness,
    ray_segment,
    slope_interval,
    tilted_min,
)
from scripts.lc_evidence.demand_envelope import radius_problem
from scripts.lc_evidence.paired_exit_support import certify, restriction
from scripts.lc_evidence.state_price_audit import path_quotes


class TestEntryExit(unittest.TestCase):
    def setUp(self):
        self.p = np.array([0.75, 1.0, 1.25, 1.1])
        self.f = np.array([[0.9, 0.8], [1.0, 1.0], [1.05, 1.22], [1.1, 0.87]])
        self.nr = self.p.mean()
        self.move = np.log(self.f[1] / self.f.mean(0))

    def test_true_weights(self):
        A = restriction(self.p, self.f, 1, self.move, 0.0, self.nr, 0.0)
        self.assertLessEqual(np.max(A @ np.full(4, 0.25)), 1.0e-12)
        self.assertLessEqual(certify(A)[1], 1.0e-10)

    def test_too_far(self):
        M = restriction(self.p, self.f, 0, [1.0, 0.0], 0.01)
        lo, hi, v, _ = certify(M)
        self.assertGreater(lo, 0)
        self.assertLessEqual(lo, hi + 1.0e-13)
        self.assertTrue((v @ M > 0.0).all())

    def test_no_common_weight(self):
        X = np.column_stack((self.p, self.p))
        A = restriction(self.p, X, 1, [0.05, -0.05], 0.0)
        self.assertGreater(certify(A)[0], 0)
        for idx in ([0, 2], [1, 3]):
            self.assertLessEqual(certify(A[idx])[1], 1.0e-10)

    def test_forbidden_basis(self):
        self.assertGreater(
            certify(restriction(self.p, self.f, 1, self.move, 0.01, basis=-0.20))[0],
            0.0,
        )

    def test_bound_monotone(self):
        ok = []
        for j in (0.0, 0.02, 0.10):
            A = restriction(self.p, self.f, 1, self.move + 0.06, j, self.nr)
            ok.append(bool(certify(A)[1] < 1.0e-10))
        self.assertEqual(ok, sorted(ok))
        self.assertTrue(ok[-1])

    def test_constructor(self):
        r = parallel_witness(self.p, self.f, 1, self.nr, 1.0, self.move)
        self.assertIsNotNone(r)
        w, x = r
        np.testing.assert_allclose(w @ self.p, self.nr)
        np.testing.assert_allclose(x[:, 1] / x[:, 0], self.f[:, 1] / self.f[:, 0])
        np.testing.assert_allclose(np.log(x[1] / (w @ x)), self.move, atol=1.0e-12)
        self.assertTrue((w > 0).all())

    def test_one_slope(self):
        q = np.array([[1.0, 2.0], [3.0, 6.0]])
        np.testing.assert_allclose(slope_interval(q, 0), [0.0, 0.0], atol=1.0e-14)
        self.assertIsNone(
            parallel_witness(np.array([1.0, 2.0]), q, 0, 1.4, 1.0, [0.0, 1.0])
        )

    def test_ray(self):
        np.testing.assert_allclose(
            ray_segment([1, 2], [1.1, 1.1], [1.5, 1.5], 1.0), [1.1, 1.5]
        )
        self.assertIsNone(ray_segment([1, 2], [2.0, 2.0], [3.0, 3.0], 0.8))
        np.testing.assert_allclose(
            ray_segment([1, 2], [1.0, 2.0], [1.0, 2.0], 1.0), [1.0, 2.0]
        )

    def test_cash_envelope(self):
        R = self.f[:, 1] / self.f[:, 0]
        m, b = anchored_rows(
            self.p, R, np.outer(self.f[:, 0], [0.87, 1.11]), 1, self.move, 0.0
        )
        w = np.full(4, 0.25)
        x = np.r_[w, w * self.f[:, 0], self.f[1, 0], w @ self.p, w @ self.f[:, 0]]
        self.assertLessEqual((m @ x - b).max(), 1.0e-12)
        x[-1] += 0.15
        self.assertGreater((m @ x - b).max(), 0.10)

    def test_bad_values(self):
        with self.assertRaises(ValueError):
            restriction(self.p, self.f, 5, self.move, 1.0)
        with self.assertRaises(ValueError):
            certify([[np.nan]])
        with self.assertRaises(ValueError):
            tilted_min([1, 2], 0.9)
        with self.assertRaises(ValueError):
            linked_revision([1, 2], [1, 1], 0, 1.0)
        with self.assertRaises(ValueError):
            slope_interval([[1, 0], [1, 2]], 0)


class TestPricingMass(unittest.TestCase):
    def test_ratio(self):
        rng = np.random.default_rng(92)
        for n in (2, 8, 16):
            x = rng.uniform(0.5, 1.6, n)
            for cap in (1.0, 1.05, 4.0, 10.0):
                result = linprog(
                    np.r_[x, 0.0],
                    A_ub=np.block(
                        [
                            [np.eye(n), -cap * np.ones((n, 1))],
                            [-np.eye(n), np.ones((n, 1))],
                        ]
                    ),
                    b_ub=np.zeros(2 * n),
                    A_eq=[np.r_[np.ones(n), 0]],
                    b_eq=[1.0],
                )
                self.assertTrue(result.success)
                self.assertAlmostEqual(tilted_min(x, cap), result.fun, places=11)

    def test_same_branch(self):
        lo, hi = linked_revision([1, 1], [2, 1], 0, 1.0)
        self.assertAlmostEqual(lo, 0.0)
        self.assertAlmostEqual(hi, np.log(2 / 1.5))
        np.testing.assert_allclose(
            linked_revision([1.0, 1.0], [1.0, 1.0], 1, 5.0), [0.0, 0.0]
        )

    def test_linked(self):
        p = [np.arange(2**j) + 1.0 for j in range(5)]
        a = path_quotes(p, np.ones(16) / 16, (0, 1))
        np.testing.assert_allclose(
            a["prices"], [1.5, 1.5, 3.5, 2.5, 2.5, 6.5, 4.5, 4.5]
        )
        self.assertAlmostEqual(a["maximum_weight_ratio"], 1.0)
        self.assertAlmostEqual(a["scores"][0, 2] + a["scores"][1, 1], np.log(3.5 / 4.5))

    def test_bad_path(self):
        p = [np.ones(2**j) for j in range(5)]
        with self.assertRaises(ValueError):
            path_quotes(p, np.r_[0, np.ones(15) / 15], (0, 0))
        with self.assertRaises(ValueError):
            path_quotes(p, np.ones(16) / 16, (2, 0))
        with self.assertRaises(ValueError):
            path_quotes(p[:4], np.ones(16) / 16, (1, 0))


class TestMomentBounds(unittest.TestCase):
    def test_orthogonal_corner(self):
        C = np.tile(np.eye(2), (4, 1, 1))
        cert = radius_problem(C, np.eye(2), np.ones(4), 0.5)
        self.assertAlmostEqual(cert["lower"], 0.75, places=6)
        self.assertAlmostEqual(cert["upper"], 0.75, places=6)
        self.assertAlmostEqual(cert["unrestricted"], 0.0)

    def test_exact(self):
        C = np.tile(np.eye(2), (4, 1, 1))
        self.assertEqual(radius_problem(C, np.eye(2), np.ones(4), 2.0)["upper"], 0.0)

    def test_non_psd(self):
        with self.assertRaises(ValueError):
            radius_problem(
                np.tile(np.eye(2), (4, 1, 1)),
                np.array([[1, 2], [2, 1]]),
                np.ones(4),
                1.0,
            )
