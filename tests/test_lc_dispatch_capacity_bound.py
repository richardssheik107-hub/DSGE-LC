"""Synthetic tests for fixed-schedule production suprema and their endpoints."""
from fractions import Fraction
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scripts.lc_evidence import dispatch_capacity_bound as cap


class CapacityBoundTests(unittest.TestCase):
    def test_common_route_vector_before_the_innovation(self):
        room = np.array([[1., 1., .25]])
        ore = np.array([[2., 2.]])
        future = np.full((1, 16, 2), 2.)
        future[0, 0] = [.125, .875]
        future[0, -1] = [.875, .125]
        result = cap.bounds(room, ore, future)
        # Reassigning the routes after the draw would suggest 1.25.
        # A single current allocation has only .125 per ore plus .25 brine.
        assert_array_equal(result['slot'], [2.25])
        assert_array_equal(result['now'], [2.25])
        assert_array_equal(result['safe'], [.5])
        self.assertTrue(result['now_closed'][0])
        self.assertFalse(result['safe_closed'][0])
        for key, value in cap.bounds(room, ore, future[:, ::-1]).items():
            assert_array_equal(value, result[key])
        witness = np.array([.10, .10, .20])
        self.assertTrue((witness <= room).all())
        self.assertTrue((future-witness[:2] > 0.).all())
        self.assertTrue(cap.classify(result['safe'], result['safe_closed'], witness.sum(), 0.)['exact'][0])

    def test_tied_limits_and_brine_capacity(self):
        room = [[1., 2., 3.], [1., 2., 3.], [0., 0., 2.], [0., 0., 0.]]
        ore = [[1., 4.], [4., 4.], [.001, .001], [2., 2.]]
        future = np.full((4, 16, 2), 4.)
        future[1, 7, 1] = 2.
        out = cap.bounds(room, ore, future)
        for k in ('slot', 'now', 'safe'):
            assert_array_equal(out[k], [6., 6., 2., 0.])
        assert_array_equal(out['now_closed'], [False, True, True, True])
        assert_array_equal(out['safe_closed'], [False, False, True, True])
        assert_array_equal(out['numerical'], np.zeros(4, dtype=bool))
        test = cap.classify(out['safe'], out['safe_closed'], out['safe'], 0.)
        assert_array_equal(test['exact'], out['safe_closed'])
        assert_array_equal(test['within'], test['exact'])

    def test_current_and_successor_balances_are_not_added(self):
        room = np.array([[1.1, 1.2, .6], [.3, .4, .5]])
        before = room.copy()
        ore = np.array([[.2, .8], [1., 1.]])
        future = np.ones((2, 16, 2))
        future[0, 5] = [.9, .4]
        out = cap.bounds(room, ore, future)
        assert_allclose(out['now'], [1.6, 1.2])
        assert_allclose(out['safe'], [1.2, 1.2])
        assert_array_equal(out['safe_closed'], [False, True])
        assert_array_equal(room, before)

    def test_only_tiny_negative_slots_are_numerical_zero(self):
        future = np.ones((2, 16, 2))
        room = np.array([[-1.e-10, .25, -.5e-10], [0., 0., 0.]])
        ore = np.ones((2, 2))
        result = cap.bounds(room, ore, future)
        assert_array_equal(result['numerical'], [True, False])
        assert_array_equal(result['safe'], [.25, 0.])
        self.assertLess(room[0, 0], 0.)
        for a in (room, ore, future):
            saved = a.flat[0]
            for bad in (np.nan, np.inf, np.nextafter(-1.e-10, -np.inf)) if a is room else (0., -.01, np.nan):
                a.flat[0] = bad
                with self.assertRaises(ValueError):
                    cap.bounds(room, ore, future)
            a.flat[0] = saved
        for bad in (future[:, :8], future[:, :, :1], future.reshape(32, 2)):
            with self.assertRaises(ValueError):
                cap.bounds(room, ore, bad)
        with self.assertRaises(ValueError):
            cap.bounds(np.ones((2, 6)), ore, future)

    def test_below_zero_open_endpoint_and_band_touch(self):
        upper = np.ones(8)
        closed = np.array([False]*6+[True, True])
        demand = np.array([-.25, -.125, 0., 1., 1.125, 1.25, 1., 1.125])
        flags = cap.classify(upper, closed, demand, .125)
        assert_array_equal(flags['exact'], [0, 0, 1, 0, 0, 0, 1, 0])
        assert_array_equal(flags['within'], [0, 1, 1, 1, 0, 0, 1, 1])
        assert_array_equal(np.flatnonzero(flags['edge']), [3])
        assert_array_equal(np.flatnonzero(flags['band_edge']), [4])
        assert_array_equal(np.flatnonzero(flags['band_above']), [5])
        assert_array_equal(np.flatnonzero(flags['band_below']), [0])
        for key, prefix in [('exact', ''), ('within', 'band_')]:
            parts = [flags[prefix+k] for k in ('above', 'below', 'edge')]
            assert_array_equal(np.sum([flags[key], *parts], axis=0), np.ones(8))

    def test_exact_rational_reference_for_narrow_bands(self):
        # Subtracting the width directly would round the first lower edge to 1.
        upper = [1., 1.e-22, 1., 1., 0., 1.25, 1.25, .25]
        width = [1.e-22, 1., 0., 0., .5, .25, .25, 1.25]
        demand = [1., 1., 1., np.nextafter(1., 0.), -.5, 1.5, 1.5, 1.5]
        closed = [False, False, False, False, True, False, True, False]
        flags = cap.classify(upper, closed, demand, width)
        for i, (u, c, d, w) in enumerate(zip(upper, closed, demand, width, strict=True)):
            u, d, w = map(Fraction, (u, d, w))
            self.assertEqual(flags['within'][i], d+w >= 0 and (d-w <= u if c else d-w < u))
            self.assertEqual(flags['exact'][i], d >= 0 and (d <= u if c else d < u))

    def test_uncapped_case_still_requires_nonnegative_production(self):
        flags = cap.classify([np.inf]*4, [True, False]*2, [-1., -.5, 0., 1.e20], .5)
        assert_array_equal(flags['exact'], [0, 0, 1, 1])
        assert_array_equal(flags['within'], [0, 1, 1, 1])
        assert_array_equal(flags['band_below'], [1, 0, 0, 0])

    def test_invalid_intervals_and_nonfinite_inputs(self):
        for args in (([0.], False, 0., 0.), ([-1.], True, 0., 0.), ([1.], 1, 0., 0.),
                     ([1.], True, np.nan, 0.), ([1.], True, 0., -.1),
                     ([-np.inf], True, 0., 0.), ([np.inf], False, np.inf, 0.),
                     ([1.], True, [1., 2.], 0.), ([1.], True, 1., np.inf)):
            with self.assertRaises(ValueError):
                cap.classify(*args)
