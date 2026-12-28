"""Independent small-box and numerical range checks for #688."""
from itertools import product
import math
import tracemalloc
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scripts.lc_evidence import dispatch_spread_range as spread


def direct(lo, hi):
    """Reference bisection and literal Cartesian enumeration for small n."""
    a, b = min(lo), max(hi)
    for _ in range(80):
        mid = (a+b)/2.
        values = np.clip(mid, lo, hi)
        if mid > values.mean():
            b = mid
        else:
            a = mid
    peak = max(np.std(v) for v in product(*zip(lo, hi, strict=True)))
    return float(np.std(values)), float(peak)


class SpreadRange(unittest.TestCase):
    def test_two_dates_touching_overlapping_and_separated(self):
        self.assertEqual(spread.bounds([0, 1], [1, 2]), (0., 1.))
        self.assertEqual(spread.bounds([2, 1], [3, 6]), (0., 2.))
        self.assertEqual(spread.bounds([-3, 1], [-1, 2]), (1., 2.5))
        self.assertEqual(spread.bounds([2, 2], [2, 2]), (0., 0.))

    def test_clipped_center_interior_and_at_breakpoint(self):
        # The third value may take the stationary center. Independent
        # endpoint choices alone would overstate the minimum.
        for third in ((-1, 8), (2, 9), (1, 2)):
            lo, hi = [0, 4, third[0]], [0, 4, third[1]]
            self.assertAlmostEqual(spread.bounds(lo, hi)[0], math.sqrt(8./3.))

    def test_small_boxes_against_literal_vertices_and_bisection(self):
        rng = np.random.default_rng(688)
        for n in range(2, 10):
            lo = rng.integers(-18, 17, n)/8
            hi = lo+rng.integers(0, 19, n)/8
            before = lo.copy(), hi.copy()
            assert_allclose(spread.bounds(lo, hi), direct(lo, hi), atol=1.e-14, rtol=0.)
            assert_array_equal((lo, hi), before)

    def test_large_shift_reflection_and_integer_precision(self):
        a, b = np.array([-7., -1., 0., 6., 9.]), np.array([-5., 3., 1., 8., 10.])
        expected = spread.bounds(a, b)
        for delta in (2.**51, -2.**51):
            self.assertEqual(spread.bounds(a+delta, b+delta), expected)
        self.assertEqual(spread.bounds(-b, -a), expected)
        self.assertEqual(spread.bounds(a.astype(np.int64)+2**60, b.astype(np.int64)+2**60), expected)

    def test_degenerate_and_extremely_different_scales(self):
        huge = np.finfo(float).max
        self.assertEqual(spread.bounds([-huge, huge], [-huge, huge]), (huge, huge))
        self.assertEqual(spread.bounds([0., 2.e-250], [0., 2.e-250]), (1.e-250, 1.e-250))
        low, high = spread.bounds([-1.e250, 0., 2.e-200], [1.e250, 0., 2.e-200])
        self.assertAlmostEqual(low/1.e-200, math.sqrt(2./3.))
        self.assertAlmostEqual(high/1.e250, math.sqrt(2.)/3.)

    def test_full_window_balanced_extremes_and_peak_workspace(self):
        # Exactly eleven of each endpoint attain the maximum.
        own_trace = not tracemalloc.is_tracing()
        if own_trace:
            tracemalloc.start()
        try:
            result = spread.bounds(np.full(22, -1.), np.ones(22))
            if own_trace:
                self.assertLess(tracemalloc.get_traced_memory()[1], 20_000_000)
        finally:
            if own_trace:
                tracemalloc.stop()
        self.assertEqual(result, (0., 1.))

    def test_malformed_boxes(self):
        for lo, hi in (([0], [1]), ([0, 1], [0]), ([0]*23, [1]*23),
                       ([0., 2.], [1., np.nextafter(2., 0.)]), ([0., np.nan], [0., 2.]),
                       ([0., 1.], [1., np.inf]), ([[0], [1]], [[0], [1]]), ([1j, 2], [2, 3])):
            with self.assertRaises(ValueError):
                spread.bounds(lo, hi)
