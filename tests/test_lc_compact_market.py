"""Synthetic checks only. These do not certify the D model or market fit."""

import unittest
from dataclasses import replace

import numpy as np

from scripts.lc_evidence.compact_bounds import change_matrix, components, stock_test
from scripts.lc_evidence.compact_market import SIGNS, Policy, Specification
from scripts.lc_evidence.compact_replay import observations, paths, score, verify


class TestCompactMarket(unittest.TestCase):
    def setUp(self):
        self.p = Policy(Specification())
        self.states = self.p.step(np.zeros(7), SIGNS)

    def test_dual_solver(self):
        for rho in (0.48, 0.8, 0.83):
            report = verify(Policy(Specification(rho=rho)))
            self.assertLess(report["coefficients"], 1e-10)
            self.assertLess(report["residual"], 1e-10)
            self.assertLess(report["radius"], 1)
            self.assertGreater(report["reachable"]["kernel_min"], 0)
            self.assertGreater(min(report["reachable"]["minimum"]), 0)

    def test_future_contract_tree(self):
        p = self.p
        parent = self.states[11]
        x, weight = parent[None, :], np.ones(1)
        for h in range(3):
            child = p.step(x[:, None, :], SIGNS)
            spot = 1 + child @ p.U[2]
            stock = p.s.target + x @ p.U[1]
            kernel = 1 - p.s.risk * p.s.hedge * stock[:, None] * (
                spot - spot.mean(axis=1)[:, None]
            )
            self.assertGreater(kernel.min(), 0)
            weight = (weight[:, None] * kernel / 16).ravel()
            self.assertAlmostEqual(weight.sum(), 1)
            self.assertAlmostEqual(weight @ spot.ravel(), p.prices(parent)[h])
            x = child.reshape(-1, 7)

    def test_prior_plan_and_storage(self):
        p = self.p
        a = p.levels(self.states)
        b = p.levels(p.step(self.states[:, None, :], SIGNS))
        np.testing.assert_allclose(a[:, 3], b[..., 1].mean(1), atol=1e-12, rtol=0)
        self.assertGreater(a[:, 9].min(), 0.0)
        no_risk = Policy(replace(p.s, risk=0))
        np.testing.assert_allclose(no_risk.levels(self.states)[:, 9], 0.0, atol=1e-14)
        np.testing.assert_allclose(no_risk.U, p.U, atol=1e-14)

    def test_scheduled_release(self):
        p = self.p
        high, low = self.states[2], self.states[0]
        self.assertEqual(high[3], low[3])
        a, b = p.step(high, SIGNS), p.step(low, SIGNS)
        np.testing.assert_allclose(a[:, 3] - b[:, 3], p.s.demand / 2, atol=1e-15)
        a, b = p.step(a, SIGNS), p.step(b, SIGNS)
        np.testing.assert_allclose(
            a[:, 3] - b[:, 3], p.s.rho * p.s.demand / 2, atol=1e-15
        )
        old = Policy(replace(p.s, release=0))
        np.testing.assert_allclose(old.levels(high), old.levels(low), atol=1e-14)
        self.assertTrue((p.prices(high)[:2] > p.prices(low)[:2]).all())

    def test_shared_code(self):
        p = self.p
        x = self.states
        y = p.step(x, SIGNS[::-1])
        z = p.step(y, SIGNS)
        a, b, c = map(p.levels, (x, y, z))
        first, second = observations(a, b), observations(b, c)
        np.testing.assert_allclose(
            first[:, 5] + second[:, 4], np.log(c[:, 5] / a[:, 7]), atol=1e-13
        )

    def test_adaptive_no_future(self):
        t = np.array([1, 2, 3, 5])
        win = np.array([0, 1])
        prior = np.zeros(24)
        other = prior.copy()
        other[1:] = 0.15
        a, b = paths(self.p, t, win, prior, 64)
        c, d = paths(self.p, t, win, other, 64)
        np.testing.assert_array_equal(a[0], c[0])
        np.testing.assert_array_equal(b[0], d[0])
        self.assertGreater(np.max(abs(b[1] - d[1])), 0.0)

    def test_no_combining_histories(self):
        x = np.full((1, 2, 2, 6), 0.1)
        y = x[:, 0].copy()
        x[0, 0, 0, 0] = 0.0
        x[0, 1, 1, 0] = 0.0
        out = score(x, y)
        self.assertEqual(out["four"], 0)
        self.assertEqual(out["six"], 0)
        self.assertGreater(out["energy"], 0)

    def test_projection(self):
        t = np.arange(55)
        X = np.stack([t, np.ones(55), np.cos(np.pi * t / 6), np.sin(np.pi * t / 6)]).T
        np.testing.assert_allclose(change_matrix() @ X, 0, atol=1e-12)

    def test_exact_variance_frontier(self):
        C = components(self.p)
        small = stock_test(self.p, C.sum(axis=0))
        self.assertIsNone(small["first_exclusion"])
        big = stock_test(self.p, 400 * C.sum(axis=0))
        self.assertTrue(big["matches"])
        self.assertIsNotNone(big["first_exclusion"])
        self.assertLess(max(big["final_vertex_stock"]), 0)
        self.assertTrue(np.all(np.abs(big["path"]) == 1))
        for factors in big["vertices"]:
            np.testing.assert_allclose(
                np.einsum("a,aij->ij", factors**2, C), C.sum(axis=0) * 400, atol=1e-11
            )
        self.assertFalse(stock_test(self.p, np.diag([0.0, 1.0]))["matches"])

    def test_invalid_target(self):
        with self.assertRaises(ValueError):
            stock_test(self.p, np.diag([1.0, -1.0]))
        with self.assertRaises(ValueError):
            stock_test(Policy(replace(self.p.s, release=0)), np.eye(2))


if __name__ == "__main__":
    unittest.main()
