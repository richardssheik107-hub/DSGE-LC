"""Public and synthetic #833 checks. No private route observations required."""
import json
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import dispatch_industry_cohorts as src


P = (.97, .45, .8)


class CohortsTests(unittest.TestCase):
    def test_authenticated_parameters(self):
        self.assertEqual(src.parameters(), P)

    def test_pending_stages_ramp_and_survival(self):
        g = src._design(8, P)
        self.assertEqual(g.shape, (8, 10))
        assert_allclose(g[:, 5], [0., 0., 0., .45, .8*.97, .97**2, .97**3, .97**4])
        assert_allclose(g[:3, 1], [0., .45, .8*.97])
        assert_allclose(g[:3, 2], [0., 0., .45])
        assert_allclose(g[:3, 3], [.45, .8*.97, .97**2])
        assert_allclose(g[:3, 4], [.8, .97, .97**2])
        for x in np.eye(g.shape[1]):
            k, _ = src._replay(len(g), x, P)
            assert_allclose(k, g@x, atol=1.e-14)

    def check_certificates(self, lo, hi, expected):
        detail, s = src.solve(lo, hi, P)
        self.assertTrue(s['ok'], s)
        json.dumps([detail, s], allow_nan=False)
        self.assertEqual(s['zero_feasible'], expected == 0.)
        self.assertLessEqual(s['lower'], expected+1.e-10)
        self.assertGreaterEqual(s['upper'], expected-1.e-10)
        self.assertLessEqual(s['gap'], 1.e-6)
        self.assertLessEqual(max(s[k] for k in ('dual','primal','recursion')), 1.e-8)
        w = detail['feasible']
        k = np.asarray(w['stock'])[:, None]
        c = np.asarray(w['conversion'])
        self.assertEqual(c[0], 1.)
        self.assertTrue((c > 0.).all() and min(w['cohorts']) >= 0.)
        self.assertTrue((lo*c*math.exp(-s['upper']) <= k*(1.+1.e-9)).all())
        self.assertTrue((hi*c*math.exp(s['upper']) >= k*(1.-1.e-9)).all())
        if expected == 0.:
            self.assertIsNone(detail['separator'])
            self.assertEqual(s['upper'], 0.)
            return s
        n, r = lo.shape
        g = src._design(n, P)
        for cert in (detail['separator'], detail['zero']):
            # Reconstruct y A and -y b without reusing the solver's matrix.
            y = np.asarray(cert['weights']).reshape(2, n, r)
            self.assertGreaterEqual(y.min(), 0.)
            self.assertAlmostEqual(y.sum(), 1.)
            self.assertGreaterEqual(((y[1]-y[0]).sum(1)@g).min(), -1.e-12)
            a = math.exp(cert['radius'])
            margins = (y[0]*lo/a-y[1]*hi*a).sum(0)/detail['scales']
            self.assertGreater(margins[0], 0.)
            self.assertAlmostEqual(margins[0], cert['separation'])
            self.assertTrue((margins[1:] >= -1.e-12).all())
        return s

    def test_exact_path_three_unknown_scales(self):
        g = src._design(29, P)
        starts = np.arange(1., g.shape[1]+1)
        data = (g@starts)[:, None]*np.array([1.e-4, 1., 1.e6])
        self.check_certificates(data, data, 0.)
        self.check_certificates(.998*data, 1.002*data, 0.)

    def test_single_decline_and_interval_endpoints(self):
        lo = np.array([[1.], [.36]])
        hi = np.array([[1.01], [.4]])
        self.check_certificates(lo, hi, .5*math.log(.97/.4))
        self.check_certificates(lo, np.array([[1.], [.97]]), 0.)

    def test_constant_conversion_is_not_a_month_specific_scale(self):
        x = np.array([[1., 4.], [4., 1.]])
        target = math.log(2.)
        a = self.check_certificates(x, x, target)
        y = x[:, ::-1]*np.array([30., .0001])
        b = self.check_certificates(y, y, target)
        self.assertLessEqual(abs(a['upper']-b['upper']), 1.e-6)

    def test_infeasibility_status_alone_has_no_force(self):
        x = np.ones((7, 1))
        with patch.object(src, '_phase', return_value=SimpleNamespace(success=False, status=2)):
            detail, stats = src.solve(x, x, P)
        self.assertFalse(stats['ok'])
        self.assertIsNone(stats['zero_feasible'])
        self.assertIsNone(detail['separator'])
        self.assertIsNone(stats['upper'])

    def test_default_pool_reuse(self):
        x = np.ones((5, 1))
        f = src._phase
        def simulated(A, b, single=True):
            if single:
                return SimpleNamespace(success=False, status=4, message='(HiGHS Status 0: Not Set)')
            return f(A, b)
        with patch.object(src, '_phase', side_effect=simulated):
            self.check_certificates(x, x, 0.)

    def test_invalid_inputs(self):
        x = np.ones((5, 1))
        for v in (2.*x, x[:, 0], x*0., x*np.nan):
            with self.assertRaises(ValueError):
                src.solve(v, x, P)


if __name__ == '__main__':
    unittest.main()
