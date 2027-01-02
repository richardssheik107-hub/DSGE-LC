"""Independent synthetic tests. No licensed data or project archives."""

import unittest
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence.compact_market import Specification
from scripts.lc_evidence.flow_bounds import envelope, vertices
from scripts.lc_evidence.linked_history import (
    locked_from_lots,
    ramp_trial,
    terminal_price_bound,
    utility_rows,
)
from scripts.lc_evidence.positive_market import (
    audit,
    continuation,
    one,
    quotes,
    settings,
    simulate,
)


class Grid(unittest.TestCase):
    def test_grid_derivative_and_domain(self):
        from scripts.lc_evidence.continuation_grid import evaluate, interpolate

        z, c, q, s = np.indices((6, 5, 5, 5), dtype=float)
        grid = (
            np.stack([1 + q**3 + s * q + c, 2 + s * s + z * q], axis=-1),
            np.ones(4),
            3,
        )
        point = np.array([1.1, 2.2, 0.1, -0.3])
        a, b, x, y, px, py = interpolate(*grid[:2], *point, 3)
        np.testing.assert_allclose([x, y, px, py], [3 * 1.1**2 + 2.2, 1.1, 2.6, 4.4])
        np.testing.assert_allclose(evaluate(grid, point[None, :]), [[a, b]])
        point[0] = 4.01
        with self.assertRaises(ValueError):
            evaluate(grid, point[None, :])

    def test_projected_tree(self):
        spec = Specification()
        p, e = settings(spec, np.zeros(4))
        x = np.r_[1.0, spec.target, 1.0, np.zeros(4)]
        for j in [1, 3]:
            grid = (np.ones((5, 5, 5, 5, 2)), np.ones(4), j)
            y, r, _ = one(x, p, e, 1, grid=grid)
            self.assertLess(r, 1e-10)
            self.assertLess(audit(x, p, e, 1, y, grid=grid)["peak"], 1e-10)
            self.assertAlmostEqual(y[0, 3], 1.0)


class Linked(unittest.TestCase):
    def test_joint_projection_against_primal(self):
        rng = np.random.default_rng(371)
        for d in [2, 3]:
            ratios = np.array([[0.94, 1.03], [1.01, 1.09], [0.88, 0.99]])[:d]
            stock = np.array([[1.0, 1.0], [0.97, 1.04], [1.03, 1.05]])[:d]
            a = rng.uniform(0.8, 1.2, (26, d))
            locked = 0.1 * np.ones_like(a)
            r = rng.uniform(0.2, 0.45, len(a))
            ans = envelope(ratios, stock, r, a, locked, locked, locked)
            qa, sa = map(vertices, (ratios, stock))
            for j, v in enumerate(r):
                bb = 0.99 * np.c_[np.ones(len(sa)), sa[:, :-1]] - sa
                points = (qa[:, None, :] + v * bb[None, :, :]).reshape(-1, d)
                n = len(points)
                sol = linprog(
                    np.r_[np.zeros(n), 1],
                    np.c_[np.r_[points.T, -points.T], -np.ones(2 * d)],
                    np.r_[a[j], -a[j]],
                    np.r_[np.ones(n), 0][None, :],
                    [1.0],
                    method="highs",
                )
                self.assertTrue(sol.success)
                self.assertAlmostEqual(sol.fun, ans["peak"][j], places=9)
                if d == 2:
                    self.assertEqual(
                        np.isfinite(ans["retime"][j]),
                        ans["total_low"][j] <= 0 <= ans["total_high"][j],
                    )

    def test_reject_binding_book(self):
        a = np.ones((1, 2))
        with self.assertRaises(ValueError):
            envelope(np.ones((2, 2)), np.ones((2, 2)), [0.3], a, a, a, a)

    def test_batch_ownership(self):
        for c, prior in ((1.0, 0.7), (0.01, 0.2), (0.0, 0.2)):
            W = 0.09375 * prior
            X = (0.75 - 0.09375) * c + (0.25 + 0.99 * 0.09375) * prior
            self.assertAlmostEqual(
                locked_from_lots(W, X), W + 0.25 * (0.75 * c + 0.25 * prior) / 0.99
            )
        with self.assertRaises(ValueError):
            locked_from_lots(1, 0)

    def test_two_leg_bound(self):
        beta = 0.25
        r = 0.19
        h = np.exp(-r)
        j = beta * h + (1.0 - beta) * np.exp(-r)
        f = np.exp(r)
        actual = terminal_price_bound(
            1.0, 1.0, 1.0, beta, np.log(h / j), np.log(f / h), 0.0
        )
        self.assertAlmostEqual(actual, r)
        self.assertTrue(np.isinf(terminal_price_bound(1.0, 1.0, 1.0, 0.8, 0.4, 0.1)))

    def test_same_utility(self):
        c = np.array([[0.25, 2.0], [1.0, 3.0]])
        m = np.array([1.0, 0.8])
        px = np.array([[1.0, 3.0], [2.0, 4.0]])
        beta = 0.97
        cuts, A = utility_rows(
            m,
            c,
            beta * m * np.mean(1 / c, 1),
            (px / c).sum(1) / (1 / c).sum(1),
            px,
            beta,
        )
        weight = 1 / cuts - np.r_[1 / cuts[1:], 0.0]
        self.assertGreater(weight.min(), 0.0)
        self.assertLess((A @ weight).max(), 1.0e-12)
        _, bad = utility_rows([1.0], [[0.5, 2.0]], [0.99], [2.2], [[1.0, 3.0]], 0.99)
        self.assertTrue((bad[0, 3] > 0).all())

    def test_correct_layer_and_rollback(self):
        @dataclass
        class Params:
            ramp_weights: tuple = (0.45, 0.8)

        class Model:
            def __init__(self):
                self.base_model = SimpleNamespace(p=Params())

            @property
            def p(self):
                return self.base_model.p

        t = SimpleNamespace(m=Model())
        old = t.m.p
        with self.assertRaises(RuntimeError), ramp_trial(t, 1):
            self.assertEqual(t.m.p.ramp_weights, (1.0, 1.0))
            raise RuntimeError()
        self.assertIs(t.m.p, old)
        t.m.__dict__["p"] = old
        with self.assertRaises(ValueError), ramp_trial(t, 0.0):
            self.fail("a shadow attribute must prevent entry")


class Positive(unittest.TestCase):
    def test_steady(self):
        spec = Specification()
        p, e = settings(spec, np.zeros(4))
        x = np.r_[1.0, spec.target, 1.0, np.zeros(4)]
        for tail in [None, continuation(spec)]:
            y, _, _ = one(x, p, e, 2, tail)
            np.testing.assert_allclose(
                y, np.tile([1.0, spec.target, 0.996, 1.0, 1.0], (273, 1)), atol=1.0e-11
            )
            self.assertLess(audit(x, p, e, 2, y, tail)["peak"], 1.0e-10)
            curve, w, _ = quotes(y, p)
            np.testing.assert_allclose(curve[0, :2], 1.0)
            self.assertTrue(np.isnan(curve[0, 2]))
            self.assertAlmostEqual(w, 1.0)

    def test_corners_and_tampering(self):
        spec = Specification()
        p, e = settings(spec, [0.08, 0.3, 0.45, 0.08])
        for z in (-2.0, 2.0):
            x = np.r_[1.0, spec.target, 1.0, z, -0.32, -0.3, 0.0]
            y, error, _ = one(x, p, e, 2)
            self.assertLess(error, 1e-8)
            r = audit(x, p, e, 2, y)
            self.assertLess(r["peak"], 1.0e-8)
            self.assertGreater(min(r["min_price"], r["min_output"]), 0.0)
            self.assertLess(min(r["min_stock"], r["min_use"]), 1.0e-10)
            y[17, 2] += 0.1
            self.assertGreater(audit(x, p, e, 2, y)["peak"], 0.09)

    def test_complete_stream(self):
        p, e = settings(Specification(), [0.05, 0.12, 0.04, 0.08])
        tape = np.array([[2, 15, 0]], dtype=int)
        l, x, s = simulate(p, e, tape, 3, 1)
        self.assertEqual(s[0, 7], 3)
        self.assertEqual(s[0, 5], 0)
        self.assertGreater(s[0, 4], 0)
        np.testing.assert_allclose(x[0, 1, :3], l[0, 0, [1, 2, 3]], atol=1e-13)
        self.assertTrue(np.isfinite(l).all())
        y, _, _ = one(x[0, 0], p, e, 3)
        np.testing.assert_allclose(l[0, 0, 5:8], quotes(y, p)[0][0], atol=1e-12)

    def test_invalid_stream(self):
        p, e = settings(Specification(), np.zeros(4))
        with self.assertRaises(ValueError):
            simulate(p, e, np.array([[16]]), 3, 0)
        with self.assertRaises(ValueError):
            one(np.zeros(7), p, e, 0)


if __name__ == "__main__":
    unittest.main()
