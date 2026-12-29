"""Synthetic full-tree purchase envelopes and direct order differences."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_commit_order as order, dispatch_commit_purchases as buyer


def sample():
    rng = np.random.default_rng(791)
    z = dict(loss=.99, late=.25, advance_share=.25, pickup_r=.09375, share=.6,
             flex_star=.4, flex_k=1.7, alpha_c=.2, alpha_s=.35, u=1.5,
             storage_linear=.03, adjustment_c=.15, advance=.75,
             C=.73, Cprev=.61, C1=rng.uniform(.4, .9, 8),
             q_point1=np.linspace(.1, .5, 8), free_prev1=np.linspace(.65, .05, 8))
    for suffix, parent, size in [('1', '', (8,)), ('2', '1', (8, 8))]:
        for name in ('P', 'point', 'picked', 'flex'):
            z[name+suffix] = rng.uniform(.1, .85, size)
        z['M_D'+parent] = rng.uniform(.5, 1.25, size)
        z['prob'+parent] = np.full(size, .125)
    z['flex1'][:3] = [0., .2, .4]
    z['flex2'][7, 7] = 0.
    return z, 1.3*z['flex1'], 1.35*z['flex2']


def direct(z, f1, f2):
    def value(flex, s):
        px = z['P'+s]+z['flex_k']*np.maximum(0., flex-z['flex_star'])
        return z['alpha_c']*px*flex/(z['alpha_s']*z['picked'+s])

    urgency = z['u']*np.maximum(0., z['share']*(f1+z['q_point1'])-z['loss']*z['free_prev1'])
    return np.r_[value(f1, '1'), value(f2, '2').ravel()], urgency


class PurchaseTests(unittest.TestCase):
    def test_eight_original_branch_envelopes(self):
        z, upper1, upper2 = sample()
        hull = buyer.lines(z, upper1, upper2)
        self.assertEqual(set(hull), {'lo_slope', 'lo_constant', 'hi_slope', 'hi_constant',
                                     'coef', 'original', 'service'})
        for key, x in hull.items():
            shape = (72, 4) if key.startswith('lo_') else (8,) if key == 'service' else (72,)
            self.assertEqual(x.shape, shape)
        for i in range(8):
            old = order.envelopes(z, i, upper1, upper2[i])
            index = np.r_[0:8, 8+8*i:16+8*i]
            for key, arr in old.items():
                np.testing.assert_allclose(hull[key][index], arr, atol=1.e-14, rtol=0.)

    def test_changes_match_exact_nonlinear_order(self):
        z, hi1, hi2 = sample()
        h = buyer.lines(z, hi1, hi2)
        f, g = z['flex1'], z['flex2']
        base = order.eval_order(z, f, g)
        old_v, old_u = direct(z, f, g)
        np.testing.assert_allclose(h['original'], old_v, atol=1.e-14, rtol=0.)
        # Isolate every weight and also change both layers at once.
        for k in range(73):
            x, y = f.copy(), g.copy()
            if k == 72:
                x, y = hi1, .27*hi2
            elif k < 8:
                x[k] = .3*f[k]
            else:
                y.flat[k-8] = .1*g.flat[k-8]
            v, u = direct(z, x, y)
            delta = -h['coef']@(v-h['original'])-h['service']@(u-old_u)
            self.assertAlmostEqual(order.eval_order(z, x, y)-base, delta, places=13)

    def test_mass_is_unnormalized_and_service_occurs_once(self):
        z, a, b = sample()
        h = buyer.lines(z, a, b)
        w = z['M_D']/8.
        np.testing.assert_allclose(h['coef'][:8], w*(.75-.09375))
        np.testing.assert_allclose(h['coef'][8:].reshape(8, 8),
                                   (.25+.99*.09375)*w[:, None]*z['M_D1']/8.)
        np.testing.assert_allclose(h['service'], .25*.25/.99*.6*w)

    def test_bounds_cover_all_levels_and_touch_at_original(self):
        z, hi1, hi2 = sample()
        h = buyer.lines(z, hi1, hi2)
        for t in np.linspace(0., 1., 33):
            x, y = t*hi1, t*hi2
            v, _ = direct(z, x, y)
            f = np.r_[x, y.ravel()]
            lo = (h['lo_slope']*f[:, None]+h['lo_constant']).max(1)
            high = h['hi_slope']*f+h['hi_constant']
            self.assertTrue(np.all(lo <= v+1.e-13) and np.all(v <= high+1.e-13))
        f = np.r_[z['flex1'], z['flex2'].ravel()]
        np.testing.assert_allclose((h['lo_slope']*f[:, None]+h['lo_constant']).max(1),
                                   h['original'], rtol=0., atol=1.e-14)

    def test_reject_partial_or_invalid_bounds(self):
        z, a, b = sample()
        for bad in (b.ravel(), b[0], b*.5, b*np.nan):
            with self.assertRaises(ValueError):
                buyer.lines(z, a, bad)
        z['M_D1'][7, 7] = 0.
        with self.assertRaises(ValueError):
            buyer.lines(z, a, b)


if __name__ == '__main__':
    unittest.main()
