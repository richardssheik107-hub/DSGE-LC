"""Synthetic tests of the same-grade procurement order bound. No private data."""
import json
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_commit_order as old
from scripts.lc_evidence import dispatch_pool_order as pool


def sample(varied=False):
    z = dict(loss=.99, late=.25, pickup_r=.09375, advance_share=.25, share=.5,
             u=.6, storage_linear=.02, alpha_c=.10, alpha_s=.20, flex_star=.5,
             flex_k=.4, adjustment_c=.15, C=10., Cprev=10., C1=np.full(8, 10.),
             spotref=.52, pref=.65, E05=0., E20=0., E201=np.zeros(8),
             advance=.75, q_point1=np.full(8, .3), free_prev1=np.ones(8))
    rng = np.random.default_rng(800)
    for s, parent, shape in [('1', '', (8,)), ('2', '1', (8, 8))]:
        z['prob'+parent] = np.full(shape, .125)
        for name, level in [('M_D'+parent, 1.), ('point'+s, 1.), ('P'+s, 1.),
                            ('flex'+s, .5), ('picked'+s, .5)]:
            z[name] = np.full(shape, level)
            if varied:
                z[name] *= rng.uniform(.5, 1.6, shape)
    if varied:
        z['C1'] += np.linspace(-.4, .3, 8)
        z['free_prev1'] = np.linspace(.02, .45, 8)
    # Choose the previous order to make the original D order residual zero.
    z['Cprev'] += old.eval_order(z, z['flex1'], z['flex2'])/z['adjustment_c']
    return z


def masks():
    return np.zeros(8, bool), np.zeros((8, 8), bool), np.zeros(8), np.zeros((8, 8))


class PoolOrderTests(unittest.TestCase):
    def test_seven_corners_needed_and_no_double_count(self):
        z = sample()
        a, b, x, y = masks()
        stats = pool.bounds(z, a, b, x, y)
        json.dumps(stats, allow_nan=False)
        cost = .65625+.25+.99*.09375
        self.assertAlmostEqual(stats['pooled'], -.5*cost)
        self.assertAlmostEqual(stats['interior'], -.5*cost)
        self.assertAlmostEqual(stats['all_zero'], .5*cost)
        self.assertAlmostEqual(stats['resource'], stats['all_zero'])
        self.assertEqual(stats['min_zero'], 7)
        self.assertEqual(stats['available_zero'], 72)
        self.assertLess(stats['error'], 1.e-13)
        a[6:] = True
        b[:] = True
        restricted = pool.bounds(z, a, b, x, y)
        self.assertEqual(restricted['available_zero'], 6)
        self.assertLess(restricted['resource'], -restricted['tol'])
        self.assertAlmostEqual(restricted['resource']-stats['interior'], 6*.65625/8.)

    def test_same_input_mix_and_original_order_tolerance(self):
        z = sample()
        for suffix in ('1', '2'):
            z['picked'+suffix] *= .5
        z['Cprev'] += old.eval_order(z, z['flex1'], z['flex2'])/z['adjustment_c']
        answer = pool.bounds(z, *masks())
        self.assertAlmostEqual(answer['pooled'], answer['xi'], places=14)
        self.assertEqual(answer['min_zero'], 0)
        self.assertEqual(answer['tol'], old.identity(z)['tol'])

    def test_exact_lower_bound_reproduces_pooled_margins(self):
        z = sample(True)
        a, b, _, _ = masks()
        stats = pool.bounds(z, a, b, z['flex1'], z['flex2'])
        self.assertEqual(stats['available_zero'], 0)
        self.assertAlmostEqual(stats['tight'], stats['pooled'], places=14)
        self.assertAlmostEqual(stats['resource'], stats['interior'], places=14)
        self.assertLess(stats['tight'], stats['interior'])
        self.assertLess(stats['error'], 1.e-13)

    def test_first_service_and_second_value_weights(self):
        z = sample(True)
        a, b, x, y = masks()
        a[:] = b[:] = True
        x[0], y[2, 4] = .40, .90
        stats = pool.bounds(z, a, b, x, y)
        # First receipt is below the kink but changes advance urgency.
        w, v = z['M_D']/8., z['M_D1']/8.
        first = w[0]*.25*.25/.99*.5*.6*.5*x[0]
        second = w[2]*v[2, 4]*(.25+.99*.09375)*.4*(y[2, 4]-.5)
        self.assertAlmostEqual(stats['resource']-stats['tight'], first+second, places=14)

    def test_unavoidable_service_at_zero_and_excluded_corners(self):
        z = sample()
        z['free_prev1'][:] = 0.
        z['Cprev'] += old.eval_order(z, z['flex1'], z['flex2'])/z['adjustment_c']
        a, b, x, y = masks()
        b[0, 0] = True
        x[1] = .01
        result = pool.bounds(z, a, b, x, y)
        self.assertEqual(result['available_zero'], 70)
        self.assertAlmostEqual(result['all_zero']-result['resource'],
                               .65625/8.+(.25+.99*.09375)/64.)
        self.assertAlmostEqual(result['interior']-result['pooled'],
                               .25*.25/.99*.5*.6*.5*.5)

    def test_invalid_bounds_masks_and_bad_original_identity(self):
        z = sample()
        a, b, x, y = masks()
        for args in ((a.astype(float), b, x, y), (a, b[0], x, y),
                     (a, b, x-.1, y), (a, b, x, y*np.nan)):
            with self.assertRaises(ValueError):
                pool.bounds(z, *args)
        with self.assertRaises(ValueError):
            pool.bounds(dict(z, E05=8.e-9), a, b, x, y)


if __name__ == '__main__':
    unittest.main()
