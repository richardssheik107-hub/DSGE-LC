"""Artificial checks for the constrained monthly benchmark. No market inputs."""

import unittest
from dataclasses import replace

import numpy as np

from scripts.lc_evidence.compact_carry import check_pair
from scripts.lc_evidence.compact_market import SIGNS, Policy, Specification
from scripts.lc_evidence.compact_obstacle import InventoryTree
from scripts.lc_evidence.compact_rolling import RollingStock


def adverse():
    p = Policy(Specification())
    rows = np.stack(
        [p.U[1] @ np.linalg.matrix_power(p.M, j) @ p.W for j in range(13, -1, -1)]
    )
    s = replace(p.s, target=0.99 * abs(rows).sum())
    x = np.zeros((1, 7))
    for e in np.where(rows > 0, -1.0, 1.0):
        x = p.step(x, e)
    return s, x


class TestTree(unittest.TestCase):
    def test_slack_agrees(self):
        p = Policy(Specification())
        x = p.step(np.zeros((2, 7)), SIGNS[[3, 7]])
        for length in (0, 1, 2, 3):
            t = InventoryTree(p.s, length)
            out = t.solve(x)
            self.assertEqual(out.count, 0)
            self.assertLess(max(out.errors), 1e-11)
            for X, Y in zip(out.states, out.levels, strict=True):
                np.testing.assert_allclose(Y, p.levels(X), rtol=0, atol=1.0e-11)

    def test_binding_changes_production(self):
        s, x = adverse()
        m = Policy(s)
        unconstrained = m.levels(x)
        r = InventoryTree(s, 3).solve(x)
        self.assertLess(unconstrained[0, 2], 0.0)
        self.assertEqual(r.root[0, 2], 0.0)
        self.assertGreater(r.dual[0][0, 0], 0.0)
        self.assertGreater(abs(r.root[0, 1] - unconstrained[0, 1]), 1e-6)
        self.assertAlmostEqual(r.root[0, 9], 0.0, places=12)
        self.assertLess(max(r.errors), 1e-9)
        self.assertGreater(r.weight_min, 0)

    def test_sparse_matches_dense(self):
        s, x = adverse()
        x = np.vstack((x, 0 * x, x))
        m = RollingStock(s, np.ones(4), 3)
        y, v, _ = m.physical(x)
        p = InventoryTree(s, 3)
        np.testing.assert_allclose(p.solve(x).root[:, :5], y, atol=1e-11, rtol=0)
        np.testing.assert_allclose(p.apply(x), v, atol=1e-11, rtol=0)

    def test_only_legal_shocks(self):
        s, x = adverse()
        r = InventoryTree(s, 2).solve(x)
        free = Policy(s)
        for j in range(2):
            A = r.states[j][0]
            W = r.states[j + 1][0].reshape(len(A), 16, 7)
            np.testing.assert_allclose(
                W[:, :, 3:] - W[:, :, 3:].mean(1)[:, None, :],
                np.broadcast_to((SIGNS @ free.W.T)[:, 3:], (len(A), 16, 4)),
                rtol=0,
                atol=1.0e-12,
            )
            np.testing.assert_allclose(
                r.levels[j][0, :, 3],
                r.levels[j + 1][0, :, 1].reshape(len(A), 16).mean(1),
                atol=1.0e-11,
                rtol=0,
            )

    def test_do_not_cut_to_zero(self):
        p = InventoryTree(Specification(), 0)
        with self.assertRaises(ArithmeticError):
            p.bind(np.zeros((1, 3)), np.array([1e-15]))
        with self.assertRaises(ArithmeticError):
            p.bind(np.array([[0.0, -0.41, 0.0]]), np.array([0.0]))

    def test_refuse_wider_shocks(self):
        s, x = adverse()
        m = RollingStock(s, np.ones(4), 3, width=1.0e-5)
        with self.assertRaises(ArithmeticError):
            m.physical(x)
        with self.assertRaises(ValueError):
            InventoryTree(s, 2, [1.0, 2.0, -1.0, 1.0])

    def test_compare_to_conditional_price(self):
        p = Policy(Specification())
        r = RollingStock(p.s, np.ones(4), 3)
        e, y, _ = r.verify(np.zeros((2, 7)))
        self.assertLess(np.max(abs(e)), 1.0e-11)
        np.testing.assert_allclose(y, p.levels(np.zeros((2, 7))), rtol=0, atol=1.0e-11)


class TestCarry(unittest.TestCase):
    def test_known_feasible(self):
        s = Specification()
        p = Policy(s)
        a, b = np.zeros(7), p.step(np.zeros(7), SIGNS[5])
        yy = p.levels(np.stack([a, b]))
        dp, _, ds = np.log(yy[1, :3] / yy[0, :3])
        basis = np.log(yy[:, 5] / yy[:, 0])
        aa = s.beta * s.survive
        c = s.carry - aa * s.hedge * s.risk * (p.exposure @ p.exposure)
        res = check_pair(
            aa,
            c,
            c,
            1 - aa + s.carry * s.target,
            dp,
            ds,
            *basis,
            (0.5, 2.0),
            (0.01, 1.0),
            width=0,
        )
        self.assertTrue(res["outer"])

    def test_separating_signs(self):
        a = check_pair(
            0.98, 0.48, 0.5, 0.2, 0.05, 0.3, 0.04, -0.05, (0.1, 2.0), (0.0, 1.0)
        )
        self.assertFalse(a["outer"])
        self.assertGreater(a["margin"], 1e-4)
        self.assertGreater(a["delta"][2], 0.25)

    def test_invalid_support(self):
        with self.assertRaises(ValueError):
            check_pair(
                0.98, 0.48, 0.5, 0.2, 0.05, 0.3, 0.04, -0.05, (1.0, 1.0), (0.0, 1.0)
            )
