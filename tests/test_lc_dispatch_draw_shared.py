"""Exhaustive short-calendar comparisons for shared primitive innovations."""
import unittest

import numpy as np
from numpy.testing import assert_array_equal

from scripts.lc_evidence import dispatch_draw_shared as shared


def panel(depths):
    matrices = []
    for i, d in enumerate(depths):
        addr = np.arange(8**d)
        # Asymmetric and nonlinear signs distinguish both cross directions.
        matrices.append(np.column_stack((np.sin(addr*.17+i)+i*.4, np.cos(addr*.11-i)-i*.3)))
    return matrices


def exhaustive(pairs, days):
    first = days[0]-2
    count = days[-1]-first+1
    digits = np.indices((8,)*count, dtype=np.int8).reshape(count, -1).T
    addresses = shared.indices(digits, pairs, days)
    values = []
    for k, (a, d) in enumerate(zip(pairs, days, strict=True)):
        width = 2 if len(a) == 64 else 3
        cols = digits[:, d-first-width+1:d-first+1].T
        expected = np.ravel_multi_index(tuple(cols), (8,)*width)
        assert_array_equal(addresses[:, k], expected)
        assert_array_equal(np.bincount(expected), np.full(len(a), len(digits)//len(a)))
        values.append(a[expected])
    sample = np.stack(values, axis=1)
    sample -= sample.mean(axis=1, keepdims=True)
    return float(np.mean(sample[:, :, 0]*sample[:, :, 1]))


class SharedDrawTests(unittest.TestCase):
    def test_exhaustive_months_with_one_or_two_shared_letters(self):
        for days, depths in (([100, 101], (2, 2)), ([100, 101], (2, 3)),
                             ([100, 101], (3, 2)), ([100, 101], (3, 3)),
                             ([100, 102], (2, 3)), ([100, 101, 102], (2, 3, 2))):
            pairs = panel(depths)
            with self.subTest(days=days, depths=depths):
                self.assertAlmostEqual(shared.exact(pairs, days), exhaustive(pairs, days), places=13)

    def test_independent_resets_can_reverse_the_sign(self):
        # Log levels (0,0), (z,z), (1.5,-1.5). The month's z appears
        # in both changes with opposite signs. Independent resets redraw z.
        z = np.repeat([-1., 1.], 4)
        current, previous = np.tile(z, 8), np.repeat(z, 8)
        a = np.column_stack((current, current))
        b = np.column_stack((1.5-previous, -1.5-previous))
        self.assertEqual(shared.exact([a, b], [10, 11]), .4375)
        self.assertEqual(shared.exact([a, b], [10, 12]), -.0625)

    def test_nonoverlapping_windows_recover_independent_expectation(self):
        days = [4, 7, 9, 19]
        pairs = panel((2, 3, 2, 3))
        def cov(a):
            x = a-a.mean(0)
            return (x[:, 0]*x[:, 1]).mean()
        between = cov(np.stack([a.mean(0) for a in pairs]))
        within = np.mean([cov(a) for a in pairs])
        self.assertAlmostEqual(shared.exact(pairs, days), between+.75*within, places=14)
        self.assertEqual(shared.exact(pairs[:1], days[:1]), 0.)

    def test_calendar_gaps_year_boundary_and_narrow_integer_types(self):
        pairs = panel((2, 3, 2))
        days = np.array([2025*12+12, 2026*12+1, 2026*12+3])
        for kind in (np.int8, np.uint8, np.uint64):
            digits = np.array([[4, 1, 2, 3, 5, 6], [7]*6], dtype=kind)
            assert_array_equal(shared.indices(digits, pairs, days),
                               [[10, 83, 46], [63, 511, 63]])

    def test_bad_order_shape_letters_and_nonfinite_values(self):
        pairs = panel((2, 3))
        for days in ([1, 1], [4, 3], [1.1, 2.], [1]):
            with self.assertRaises(ValueError):
                shared.exact(pairs, days)
        for bad in (np.ones((2, 3), int), np.ones((2, 4)), np.array([[0, 1, 2, -1]]),
                    np.array([[0, 1, 2, 8]]), np.ones(4, int)):
            with self.assertRaises(ValueError):
                shared.indices(bad, pairs, [1, 2])
        for bad in (np.ones((8, 2)), np.ones((64, 3)), np.full((512, 2), np.nan)):
            with self.assertRaises(ValueError):
                shared.exact([bad], [1])
