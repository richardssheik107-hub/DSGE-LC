import math
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_gate_bound as gate


class GateBoundTests(unittest.TestCase):
    def test_closed_interval_from_opposite_quantity_corners(self):
        b = np.array([.35, .8, .8])
        g = np.array([.7, 1.17, 1.4])
        target = np.array([.22, .12, -.07, -.48])
        out = gate.intervals(b, g, target)
        self.assertEqual(set(out), {'lo', 'hi', 'lower_closed', 'upper_closed', 'feasible', 'fixed'})
        lo = math.exp(.11) + .99 * b - b * math.exp(-.06) - g
        hi = math.exp(.13) + .99 * b - b * math.exp(-.08) - g
        np.testing.assert_allclose(out['lo'], lo, rtol=0., atol=1.e-15)
        np.testing.assert_allclose(out['hi'], hi, rtol=0., atol=1.e-15)
        for key in ('lower_closed', 'upper_closed', 'feasible'):
            np.testing.assert_array_equal(out[key], [True, True, True])
        np.testing.assert_array_equal(out['fixed'], [False, True, False])
        # Only production and stock are gates for the physical interval.
        target[[0, 3]] = [.01, -.001]
        for key, recalc in gate.intervals(b, g, target).items():
            np.testing.assert_array_equal(recalc, out[key])

    def test_strict_sign_edges_are_carried_to_both_gate_endpoints(self):
        eps, band = gate.bands.EPS, gate.bands.BAND
        b = .4
        for sign in (-1., 1.):
            q = s = sign * 2 * eps
            lower, upper = (eps, q + band) if sign > 0 else (q - band, -eps)
            lo = np.exp(lower) + b * (.99 - np.exp(upper))
            hi = np.exp(upper) + b * (.99 - np.exp(lower))
            old = [lo, (lo + hi) / 2, hi]
            result = gate.intervals([b] * 3, old, [0., q, s, 0.])
            for key in ('lower_closed', 'upper_closed'):
                np.testing.assert_array_equal(result[key], [False, False, False])
            np.testing.assert_array_equal(result['feasible'], [True, True, True])
            np.testing.assert_array_equal(result['fixed'], [False, True, False])
            self.assertEqual(result['lo'][0], 0.)
            self.assertEqual(result['hi'][-1], 0.)

    def test_zero_direction_bin_includes_its_endpoints(self):
        eps = gate.bands.EPS
        b = .4
        lo = np.exp(-eps) + b * (.99 - np.exp(eps))
        hi = np.exp(eps) + b * (.99 - np.exp(-eps))
        rec = gate.intervals([b] * 2, [lo, hi], [0., eps, -eps, 0.])
        for key in ('lower_closed', 'upper_closed', 'feasible', 'fixed'):
            np.testing.assert_array_equal(rec[key], [True, True])

    def test_open_production_and_stock_edges_bind_opposite_dispatch_ends(self):
        eps, band = gate.bands.EPS, gate.bands.BAND
        b = .4
        q, s = 2 * eps, .15
        lo = np.exp(eps) + b * (.99 - np.exp(s + band))
        hi = np.exp(q + band) + b * (.99 - np.exp(s - band))
        q_open = gate.intervals([b, b], [lo, hi], [0., q, s, 0.])
        np.testing.assert_array_equal(q_open['lower_closed'], [False, False])
        np.testing.assert_array_equal(q_open['upper_closed'], [True, True])
        np.testing.assert_array_equal(q_open['fixed'], [False, True])

        q, s = .15, 2 * eps
        lo = np.exp(q - band) + b * (.99 - np.exp(s + band))
        hi = np.exp(q + band) + b * (.99 - np.exp(eps))
        s_open = gate.intervals([b, b], [lo, hi], [0., q, s, 0.])
        np.testing.assert_array_equal(s_open['lower_closed'], [True, True])
        np.testing.assert_array_equal(s_open['upper_closed'], [False, False])
        np.testing.assert_array_equal(s_open['fixed'], [True, False])

    def test_nonnegative_dispatch_floor_and_empty_interval(self):
        out = gate.intervals([.1, 6., 9.], [.5, .5, .5], [0., .03, .15, 0.])
        self.assertGreater(out['lo'][0], -.5)
        np.testing.assert_array_equal(out['lo'][1:], [-.5, -.5])
        np.testing.assert_array_equal(out['feasible'], [True, True, False])
        self.assertGreater(out['hi'][1], -.5)
        self.assertLess(out['hi'][2], -.5)
        self.assertTrue(out['lower_closed'][1])

    def test_touching_zero_requires_a_closed_upper_gate_endpoint(self):
        eps, band = gate.bands.EPS, gate.bands.BAND
        for q, q_hi, closed in ((np.log(2) - band, np.log(2), True), (-2 * eps, -eps, False)):
            target = [0., q, .12, 0.]
            b = np.exp(q_hi) / (np.exp(target[2] - band) - .99)
            out = gate.intervals([b], [.6], target)
            self.assertEqual(out['lo'][0], -.6)
            self.assertEqual(out['hi'][0], -.6)
            self.assertTrue(out['lower_closed'][0])
            self.assertEqual(out['upper_closed'][0], closed)
            self.assertEqual(out['feasible'][0], closed)
            self.assertFalse(out['fixed'][0])

    def test_shape_domain_and_unrepresentable_extremes_are_rejected(self):
        for b, g, truth in (([[1.]], [1.], [0.] * 4), ([], [], [0.] * 4),
                            ([0.], [1.], [0.] * 4), ([1.], [0.], [0.] * 4),
                            ([1.], [1., 2.], [0.] * 4), ([1.], [1.], [0.] * 3),
                            ([1. + 1j], [1.], [0.] * 4), ([np.nan], [1.], [0.] * 4),
                            ([1.], [1.], [0., 0., np.inf, 0.]), ([1.], [1.], [0., -1000., 0., 0.]),
                            ([1.], [1.], [0., 0., 1000., 0.])):
            with self.subTest(b=b, g=g, truth=truth), self.assertRaises(ValueError):
                gate.intervals(b, g, truth)
