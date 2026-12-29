"""Synthetic tests for the interior pooled-input allocation in #798."""
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import brentq

from scripts.lc_evidence.dispatch_pool_resources import resources


def sample():
    r = dict(alpha_n=.49, alpha_s=.15, alpha_c=.2, a0=1.13, A=1.95, al=1.35,
             epsilon=2.35, flex_k=.7, flex_star=.36, chi=1., eta=1., gamma=np.ones(4))
    for suffix, i in (('1', np.arange(8)), ('2', np.arange(8, 72).reshape(8, 8))):
        r['omega'+suffix] = .21 + .004*i
        r['picked'+suffix] = .28 + .006*i
    return r, 4, np.linspace(.56, 1.14, 9), np.linspace(.12, .6, 9), np.linspace(.84, 1.3, 9)


class TestPool(unittest.TestCase):
    def test_nesting_at_optimal_split(self):
        """Compare to separate-input FOCs and a scalar direct price-index root."""
        r, s, Q, _, P = sample()
        L = np.r_[r['picked1'][s], r['picked2'][s]]
        f = L*.15/.2
        actual = resources(r, s, Q, f, P)
        self.assertEqual(set(actual), {'wage', 'output', 'worker', 'V', 'sales', 'yb'})
        for i, om in enumerate(np.r_[r['omega1'][s], r['omega2'][s]]):
            sales = (P[i]+.7*max(0., f[i]-.36))*f[i]/.15

            def battery(w):
                return 1.95*(.49*sales/w)**.49*f[i]**.15*L[i]**.2

            def index(w):
                return (1.-om)*(w/1.13)**(-1.35) + om*(sales/battery(w))**(-1.35) - 1.

            wage = brentq(index, 1.e-5, 1.e3, xtol=1.e-14)
            yb = battery(wage)
            output = sales/(om*(sales/yb)**(-1.35))
            labor = (output-.51*sales)/wage+Q[i]/1.35
            expected = dict(wage=wage, output=output, worker=wage/labor, V=.2*sales/L[i],
                            sales=sales, yb=yb)
            for k in expected:
                assert_allclose(actual[k][i], expected[k], rtol=3.e-12)

    def test_envelope_and_worker(self):
        r, s, Q, f, P = sample()
        r.update(chi=1.15, eta=1.2, gamma=np.array([1.4, 1., 1., 1.]))
        z = resources(r, s, Q, f, P)
        L = np.r_[r['picked1'][s], r['picked2'][s]]
        omega = np.r_[r['omega1'][s], r['omega2'][s]]
        G = L+f
        assert_allclose(z['V'], P+.7*np.maximum(f-.36, 0.))
        assert_allclose(z['sales'], z['V']*G/.35)
        nd = .49*z['sales']/z['wage']
        unpooled = 1.95*nd**.49*f**.15*L**.2
        self.assertTrue(np.all(z['yb'] > unpooled))
        yb = 1.95*nd**.49*(G*3./7.)**.15*(G*4./7.)**.2
        assert_allclose(z['yb'], yb)
        p0, pb = z['wage']/1.13, z['sales']/yb
        assert_allclose((1.-omega)*p0**(-1.35)+omega*pb**(-1.35), 1., atol=4.e-14, rtol=0.)
        assert_allclose(yb, z['output']*omega*pb**(-2.35))
        labor = (z['output']-.51*z['sales'])/z['wage'] + Q/1.35
        assert_allclose(z['worker']**1.4*1.15*labor**1.2, z['wage'])

    def test_fixed_total_and_marginal_price(self):
        r, s, Q, f, P = sample()
        before = resources(r, s, Q, f, P)
        r['picked1'][s] += .04
        r['picked2'][s] += .04
        price = P + .7*(np.maximum(f-.36, 0.)-np.maximum(f-.04-.36, 0.))
        after = resources(r, s, Q, f-.04, price)
        for key in before:
            assert_allclose(before[key], after[key], rtol=2.e-13)
        changed = resources(r, s, Q, f-.04, P)
        self.assertLess(changed['sales'][-1], before['sales'][-1])

    def test_domain_and_one_sided_limit(self):
        r, s, Q, f, P = sample()
        f[2] = 1.e-12
        self.assertTrue(resources(r, s, Q, f, P)['sales'][2] > 0.)
        f[2] = 0.
        for args in ((s, Q, f, P), (s, Q, Q, P[:-1]), (-1, Q, Q, P), (s, Q, Q, -P)):
            with self.assertRaises(ValueError):
                resources(r, *args)
        r['picked2'][s, 4] = 0.
        with self.assertRaises(ValueError):
            resources(r, s, Q, Q, P)


if __name__ == '__main__':
    unittest.main()
