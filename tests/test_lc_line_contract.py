import unittest

import numpy as np

from scripts.lc_evidence import line_contract as lc


class TestLineContract(unittest.TestCase):
    def test_scale_and_affine(self):
        a = np.array([1., 2., 3.])
        x, _, _ = lc.test_timing(a, a, 2*a, 0.)
        self.assertEqual((x['scale_lower'], x['scale_upper'], x['max_common']), (2., 2., 3))
        x, _, _ = lc.test_timing(a, a, 3*a-1, 0.)
        self.assertEqual(x['max_common'], 1)
        self.assertAlmostEqual(x['minimax_cny_t'], 0.)
        self.assertAlmostEqual(x['highest_intercept_zero_error'], -1.)
        self.assertGreater(x['nonnegative_minimax'], 0.)
        x, _, _ = lc.test_timing(a, a, np.array([1., 4., 3.]), 0.)
        self.assertAlmostEqual(x['minimax_cny_t'], 1.)
        with self.assertRaises(ValueError):
            lc.test_timing(a, a-1, a, 0.)

    def test_raster_constraints(self):
        H = np.array([[1., 0.], [.5, .5], [0., 1.]])
        y = np.array([10., 20., 30.])
        np.testing.assert_allclose(lc.line_bounds(H, y-1, y+1, 3), [[8, 12], [28, 32]])
        with self.assertRaises(ValueError):
            lc.line_bounds(H, y-4, y+4, 3)

    def test_endpoints_and_scale(self):
        q = np.array([-.1, .05, .12])
        cpi = np.ones(4)
        a = np.array([2., 3., 4., 4.2])
        lo, hi = lc.extrema(q, cpi, a, a)
        self.assertAlmostEqual(lo, hi)
        self.assertAlmostEqual(np.cov(q, np.diff(np.log(a)))[0, 1]/np.var(q, ddof=1), lo)
        x = lc.extrema(q, cpi, a, a+.5)
        self.assertLess(x[0], lo)
        self.assertGreater(x[1], hi)
        np.testing.assert_allclose(x, lc.extrema(q, cpi, a*2, (a+.5)*2))

    def test_archive(self):
        m = lc.validate(lc.read(lc.OUT))
        self.assertEqual([x['max_common'] for x in m['windows']], [8, 11, 11, 11, 11, 11, 11, 12])
        self.assertTrue(all(x['nonnegative_minimax'] > 0 for x in m['windows'][:-1]))
        self.assertGreater(m['envelope'][0]['low_any'], 0)
        self.assertTrue(all(x['low_any'] > 0 for x in m['envelope']
                            if x['window'] == 'panel' and x['quantity'] == 'book_t'))
        joint = m['joint_daily']
        self.assertLessEqual(joint['lower'], joint['feasible'])
        self.assertLess(joint['feasible'], 0.)
        self.assertLess(joint['feasible']-joint['lower'], 1e-5)
        self.assertEqual(m['within_rounding'], 9)
