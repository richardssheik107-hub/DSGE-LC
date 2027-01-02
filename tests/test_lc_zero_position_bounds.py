"""Synthetic cross-checks for marginal deferred contracts at fixed holdings."""

import unittest

import numpy as np

from scripts.lc_evidence.zero_position_bounds import joint_exit, quote_box


class TestZeroPosition(unittest.TestCase):
    def test_interior_conflict(self):
        h = [[-0.4, 0.6, -0.2]]
        radius, lo, hi = quote_box([[0.0, 0.2, 0.0]], h, 0.6, [[0.65, 0.59, 0.58]])
        self.assertAlmostEqual(radius[0, 1], 0.20000001)
        self.assertGreater(lo[0] - hi[0], 0.069)

    def test_large_limit_tightens_gain(self):
        r, l, u = quote_box([[-0.25, 0.25]], [[-2, 2]], 2.0, [[1.3, 1.3]])
        self.assertAlmostEqual(r[0, 0], 0.250000005, places=12)
        self.assertTrue(l[0] < u[0])

    def test_gross_near_fail(self):
        with self.assertRaises(ValueError):
            quote_box([[0.01, -0.01]], [[0.0, 0.0]], 1.0, [[1.0, 1.0]])

    def test_invalid(self):
        for p in ([[2.0, -2.0]], [[0.5, -0.45]], [[np.nan, 0.0]]):
            with self.assertRaises(ValueError):
                quote_box([[0.0, 0.0]], p, 1.0, [[1.0, 1.0]])

    def test_midpoint(self):
        w = [[[0.6, 0.4], [0.4, 0.6]]]
        ans = joint_exit(w, [[0.005, 0.005]], [[0.1, 0.1]], [[1.0, 1.0]])
        self.assertTrue(ans["witness"][0])
        self.assertAlmostEqual(ans["third"][0], 0.55)

    def test_shared_exit_not_two_witnesses(self):
        w = [[[0.9, 0.1], [0.1, 0.9]]]
        ans = joint_exit(w, [[0.01, 0.01]], [[0.1, 0.6]], [[0.4, 0.9]])
        self.assertTrue(ans["reject"][0])
        self.assertAlmostEqual(ans["separation"][0], 0.14)

    def test_unresolved_is_not_rejected(self):
        w = [[[0.9, 0.1], [0.1, 0.9]]]
        ans = joint_exit(w, [[0.01, 0.01]], [[0.1, 0.4]], [[0.6, 1.2]])
        self.assertTrue(ans["unresolved"][0])
        self.assertFalse(ans["reject"][0])

    def test_empty_child_not_parent_rejection(self):
        w = [[[0.9, 0.1], [0.1, 0.9]]]
        ans = joint_exit(w, [[0.01, 0.01]], [[0.6, 0.7]], [[0.5, 0.9]])
        self.assertTrue(ans["empty"][0])
        self.assertFalse(ans["reject"][0])
        self.assertFalse(ans["witness"][0])

    def test_double_probability(self):
        with self.assertRaises(ValueError):
            joint_exit(
                [[[0.25, 0.25], [0.25, 0.25]]], [[0.0, 0.0]], [[0.3, 0.4]], [[0.7, 0.8]]
            )


if __name__ == "__main__":
    unittest.main()
