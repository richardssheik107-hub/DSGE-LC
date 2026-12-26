"""Synthetic checks for #594's objective split and selective decrease rule."""
import unittest

import numpy as np
from numpy.testing import assert_array_equal

from scripts.lc_evidence import delivery_worker_direction as direction


def layers():
    return [np.zeros((8**j, 32)) for j in range(5)]


class ObjectiveSplitTest(unittest.TestCase):
    def test_groups_and_equal_weight_for_each_layer(self):
        rows = layers()
        for j, r in enumerate(rows):
            r[:, 6] = j+1
            r[:, 10] = 2*j+1
            r[:, 11] = j+2
            r[:, 12] = j+3
            r[:, 31] = -1.5
        z = direction.split(rows)
        self.assertIsInstance(z, np.ndarray)
        self.assertEqual(z.shape, (3,))
        self.assertTrue(np.issubdtype(z.dtype, np.floating))
        # W: 30 from four dynamic layers plus 81 from the leaf.
        # Portfolio: 54+86, with both leaf columns assigned to the remainder.
        assert_array_equal(z, [111., 140., 205.25])

    def test_sparse_equations_use_their_own_layer_denominator(self):
        rows = layers()
        rows[0][0, 6] = -2.
        rows[2][45, 12] = 4.
        rows[3][7, 6] = -16.
        rows[4][3421, 10] = -32.
        rows[4][4095, 11] = -8.
        rows[4][341, 12] = 4.
        assert_array_equal(direction.split(rows), [4.+.5+.25, .25, .015625+.00390625])

    def test_rejects_nonfinite_and_incorrect_shapes(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                rows = layers()
                rows[4][-1, 12] = value
                with self.assertRaises(ValueError):
                    direction.split(rows)
        wrong = [layers()[:-1], layers()+[np.zeros((1, 32))]]
        for bad in (np.zeros((8**2, 31)), np.zeros((8**2, 1, 32)), np.zeros((8**2-1, 32))):
            rows = layers()
            rows[2] = bad
            wrong.append(rows)
        for rows in wrong:
            with self.subTest(shapes=[r.shape for r in rows]):
                with self.assertRaises(ValueError):
                    direction.split(rows)


class SelectiveDecreaseTest(unittest.TestCase):
    def test_full_threshold_is_strict_and_remainder_threshold_is_inclusive(self):
        alpha = 1.
        factor = 1.-2.*1.e-4*alpha
        before = np.array([.5, 1., .5])
        full_boundary = 2.*factor
        self.assertFalse(direction.dominates(before, np.array([0., full_boundary, 0.]), alpha))
        self.assertTrue(direction.dominates(
            before, np.array([0., np.nextafter(full_boundary, np.inf), 0.]), alpha))
        self.assertTrue(direction.dominates(before, np.array([factor, 4., 0.]), alpha))
        self.assertFalse(direction.dominates(
            before, np.array([np.nextafter(factor, np.inf), 4., 0.]), alpha))

    def test_remaining_terms_are_joint_and_middle_need_not_rise(self):
        alpha = 1.
        # The worker term rises. The remaining two terms still decrease jointly.
        self.assertTrue(direction.dominates(
            np.array([.2, 5., 8.]), np.array([.3, 8., 7.7]), alpha))
        # All terms decrease, but the middle term decreases too little for full Armijo.
        self.assertTrue(direction.dominates(
            np.array([1., 10., 1.]), np.array([.99975, 9.9995, .99975]), alpha))

    def test_alpha_changes_the_decrease_requirement(self):
        before = np.array([1., 2., 0.])
        after = np.array([.99985, 3., 0.])
        self.assertFalse(direction.dominates(before, after, 1.))
        self.assertTrue(direction.dominates(before, after, .5))
        self.assertFalse(direction.dominates(np.zeros(3), np.zeros(3), .5))
        self.assertTrue(direction.dominates(np.zeros(3), np.array([0., 1., 0.]), .5))
