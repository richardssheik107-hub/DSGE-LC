"""Independent checks on two synthetic lines. No private histories or model solves."""
import json
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import dispatch_industry_invest as src

P = (.97, .45, .8)


def trajectory(opening, starts):
    """Physical recursion, not a multiplication by the LP's design matrix."""
    m, b1, b2, z1, z2 = opening
    path = []
    for j in list(starts)+[0.]*3:
        path.append(m+.45*z1+.8*z2)
        m, b1, b2, z1, z2 = .97*(m+z2), b2, j, b1, .97*z1
    return path


def synthetic(a, b):
    return np.array([trajectory([1., 0., 0., 0., 0.], a),
                     trajectory([2., 0., 0., 0., 0.], b)]).T


class InvestTests(unittest.TestCase):
    def check_dual(self, d, lo, hi, scales, mode):
        n = len(lo)
        weights = np.array(d['weights'])
        self.assertGreaterEqual(weights.min(), 0.)
        self.assertAlmostEqual(weights.sum(), 1.)
        a = math.exp(d['radius'])
        low, high = lo/scales/a, hi/scales*a
        # Rebuild the columns by independent impulse experiments.
        impulses = np.eye(5+max(n-3, 0))
        G = np.array([trajectory(v[:5], v[5:])[:n] for v in impulses]).T
        lower, upper = weights[:4*n].reshape(2, 2, n).transpose(1, 2, 0)
        columns = G.T@(upper-lower)
        self.assertGreaterEqual((columns[:5] if mode == 'zero' else columns).min(), -1.e-12)
        separation = float((lower*low-upper*high).sum())
        if mode == 'fixed':
            lower, upper = weights[4*n:-2].reshape(2, 2, n).transpose(1, 2, 0)
            norm = weights[-2]-weights[-1]
            scaled = G.T@(upper-lower)
            self.assertGreaterEqual(scaled[:5].min(), -1.e-12)
            self.assertTrue((scaled[5:].sum(1) >= -1.e-12).all())
            self.assertTrue(((low*lower-high*upper).sum(0)+norm >= -1.e-12).all())
            separation -= norm
        self.assertGreater(separation, 0.)
        self.assertAlmostEqual(separation, d['separation'], places=12)

    def checked(self, x, mode='fixed', hi=None):
        if hi is None:
            hi = x
        d, s = src.solve(x, hi, P, mode)
        self.assertTrue(s['ok'], s)
        json.dumps([d,s], allow_nan=False)
        self.assertLessEqual(max(s[k] for k in ('primal','dual','recursion','share_error')), 1.e-8)
        self.assertLessEqual(0., s['lower'])
        self.assertLessEqual(s['lower'], s['upper'])
        self.assertLessEqual(s['upper']-s['lower'], 1.e-6)
        if s['zero_feasible']:
            self.assertEqual(s['upper'], 0.)
            self.assertIsNone(d['separator'])
        else:
            for k in ('zero', 'separator'):
                self.check_dual(d[k], x, hi, d['scales'], mode)
        w = d['feasible']
        vectors = np.array(w['cohorts'])
        self.assertTrue((vectors >= 0.).all())
        paths = np.array([trajectory(v[:5], v[5:])[:len(x)] for v in vectors]).T
        assert_allclose(paths, w['stock'])
        self.assertTrue((np.log(x/paths) <= s['upper']+1.e-8).all())
        self.assertTrue((np.log(paths/hi) <= s['upper']+1.e-8).all())
        starts = vectors[:, 5:]
        if mode == 'zero':
            self.assertTrue((starts == 0.).all())
        if mode == 'fixed' and starts.sum() > 0.:
            share = w['share']
            self.assertTrue(0. <= share <= 1.)
            assert_allclose(starts[0], share*starts.sum(0), atol=1.e-10)
            assert_allclose(starts[1], (1.-share)*starts.sum(0), atol=1.e-10)
        return w, s

    def test_independent_opening_and_two_pending_stages(self):
        x = np.array([trajectory([1., 1., .5, .2, .1], [0.]*8),
                      trajectory([3., .1, 2., .1, 1.], [0.]*8)]).T
        self.assertGreater(np.ptp(x[:, 0]/x[:, 1]), .1)
        for mode in src.MODES:
            _, s = self.checked(x, mode)
            self.assertTrue(s['zero_feasible'])

    def test_both_endpoint_shares(self):
        j = [0., 0., 2., 0., 1., 0.]
        x = synthetic(j, [0.]*len(j))
        for data, answer in ((x, 1.), (x[:, ::-1], 0.)):
            w, s = self.checked(data)
            self.assertTrue(s['zero_feasible'])
            self.assertAlmostEqual(w['share'], answer)
            self.assertFalse(self.checked(data, 'zero')[1]['zero_feasible'])

    def test_multiplier_cannot_hide_an_impossible_line(self):
        # The healthy line admits no starts. Setting the damaged line's
        # multiplier to zero alone would therefore give a false positive.
        x = np.array([[1., 1.], [.97, .4]])
        for data in (x, x[:, ::-1]):
            for mode in src.MODES:
                _, s = self.checked(data, mode)
                exact = .5*math.log(.97/.4)
                self.assertFalse(s['zero_feasible'])
                self.assertLessEqual(s['lower'], exact)
                self.assertGreaterEqual(s['upper']+1.e-10, exact)

    def test_unscaled_shares_survive_unequal_openings(self):
        a = [0., 0., 2., 0., 1., 0., 0.]
        x = synthetic(a, [1.5*v for v in a])
        for data, answer in ((x, .4), (x[:, ::-1], .6), (x*[.01, 2.], .01/(.01+3.))):
            w, s = self.checked(data)
            self.assertTrue(s['zero_feasible'])
            self.assertAlmostEqual(w['share'], answer, places=8)

    def test_moving_composition_can_be_essential(self):
        x = synthetic([0., 0., 2., 0., 0., 0.], [0., 0., 0., 3., 0., 0.])
        results = {k:self.checked(.999*x, k, 1.001*x)[1] for k in src.MODES}
        self.assertTrue(results['independent']['zero_feasible'])
        self.assertGreater(results['fixed']['lower'], 0.)
        self.assertLess(results['fixed']['upper'], results['zero']['lower'])
        reverse = self.checked(.999*x[:, ::-1], hi=1.001*x[:, ::-1])[1]
        self.assertLessEqual(abs(reverse['upper']-results['fixed']['upper']), 1.e-6)

    def test_three_levels_reveal_no_new_starts(self):
        x = np.array([[1., 2.], [1.1, 1.8], [1.2, 1.7]])
        values = [self.checked(x, k)[1]['upper'] for k in src.MODES]
        self.assertLessEqual(np.ptp(values), 1.e-6)

    def test_no_decision_by_solver_status(self):
        x = np.ones((5, 2))
        with patch.object(src.cohorts, '_phase', return_value=SimpleNamespace(status=2, success=False)):
            d, s = src.solve(x, x, P)
        self.assertFalse(s['ok'])
        self.assertIsNone(s['zero_feasible'])
        self.assertIsNone(d['separator'])
        self.assertIsNone(s['upper'])

    def test_invalid_input(self):
        x = np.ones((6, 2))
        for other in (x[:, 0], x[:, :1], 2.*x, x*0., x*np.nan):
            with self.assertRaises(ValueError):
                src.solve(other, x, P)
        with self.assertRaises(ValueError):
            src.solve(x, x, P, 'monthly')


if __name__ == '__main__':
    unittest.main()
