"""Portable witnesses and wrong-kernel counterexamples for the independent 362 review."""
from math import log
import unittest
from tests.lc_live_highs import setUpModule

import numpy as np

from scripts.lc_evidence import live_hull_check as hc
from scripts.lc_evidence.record import read


class HullTests(unittest.TestCase):
    def test_scaled_lp_respects_original_band(self):
        x = np.array([.56000000, .56000003, .56000004])
        y = np.array([.54, .57, .58])
        price, tol = x[0], 1.e-8
        limits, violation = hc.lp(x, y, price, tol)
        self.assertLessEqual(violation, hc.LIMITS['duality_scaled'])
        np.testing.assert_allclose(limits, (.54, .55), rtol=0, atol=1.e-10)
        # Artificially tiny price differences amplify rounding at price+tol.
        np.testing.assert_allclose(hc.hull(x, y, price, tol), limits, rtol=0, atol=2.e-10)
        self.assertLess(limits[1], y.max())

    def test_duplicate_prices_and_empty(self):
        x = np.array([1., 1., 1., 2., 2.])
        y = np.array([4., 1., 3., 5., 2.])
        for price, expected in [(1., (1., 4.)), (1.5, (1.5, 4.5)), (2., (2., 5.))]:
            for values in [hc.hull(x, y, price, 0.), hc.lp(x, y, price, 0.)[0]]:
                np.testing.assert_allclose(values, expected, rtol=0, atol=1.e-12)
        self.assertTrue(np.isnan(hc.hull(x, y, 3., 1.e-8)).all())
        self.assertTrue(np.isnan(hc.lp(x, y, 3., 1.e-8)[0]).all())
        with self.assertRaises(ValueError):
            hc.hull(x, y, 1., -1.)

    def test_both_intersections_and_feasible_atoms(self):
        x = np.array([1., 3., 5., 3., 3.])
        y = np.array([1., 2., 5., 6., 7.])
        np.testing.assert_allclose(hc.hull(x, y, 3., .5), (1.75, 7.))
        np.testing.assert_allclose(hc.lp(x, y, 3., .5)[0], (1.75, 7.))
        rng = np.random.default_rng(362)
        for _ in range(4):
            p, f = rng.uniform(.99, 1.01, (2, 16))
            v = hc.hull(p, f, p.mean(), 1.e-8)
            np.testing.assert_allclose(hc.lp(p, f, p.mean(), 1.e-8)[0], v, atol=1.e-12, rtol=0)

    def test_state_prices_not_unweighted(self):
        names = ['E22.futures_I', 'E22.futures_D', 'E22.futures_F_subgradient',
                 'E35.bond_euler_WID[0]', 'E35.bond_euler_WID[1]', 'E35.bond_euler_WID[2]',
                 'E35.bond_euler_F', 'E27.premium_decomposition_redundant_audit', 'E26.futures_market']
        gamma, prob = np.ones(4), np.ones(16)/16
        c = np.ones((1, 1, 16, 4))
        c[:, :, 8:] = 2.
        current = np.ones((1, 1))
        # Two equally sized groups: shadow weights 2/3 and 1/3.
        p = np.repeat([1., 4.], 8).reshape(1, 1, 16)
        parent = dict(consumption=np.ones((1, 1, 4)), forward=2.*current, spot=current,
                      bond_price=.75*current, forecast=2.5*current, h=np.zeros((1, 1, 3)),
                      premium=.5*current, basis=current)
        child = dict(consumption=c, gamma=gamma, labels=names, parent_raw=np.zeros((1, 1, len(names))),
                     spot=p, forward=p+1.)
        shadow, err, _, _ = hc.kernel(parent, child, 1., gamma, prob)
        np.testing.assert_allclose(shadow, 3.)
        self.assertLess(err.max(), 1.e-12)
        with self.assertRaises(ValueError):
            hc.kernel(parent, dict(child, consumption=np.ones_like(c)), 1., gamma, prob)
        with self.assertRaises(ValueError):
            hc.kernel(parent, child, 1., gamma, np.arange(16)/120.)

    def test_fixed_contract_and_log_slope(self):
        p = np.tile([1., 2.], (12, 1, 8))
        f = 2*p
        price = np.full((12, 1), 1.25)
        shadow = np.full((12, 1, 3), 2.5)
        vals, missing, _, _ = hc.extremal(p, f, price, shadow, 0.)
        self.assertFalse(missing.any())
        np.testing.assert_allclose(vals[0, 0, 1, 0], [log(2.), log(2.)])
        np.testing.assert_allclose(vals[0, 0, 1, 1], [log(2./2.5), log(4./2.5)])
        np.testing.assert_allclose(vals[0, 0, 1, 2], [log(2./1.25), log(4./1.25)])

    @unittest.skipUnless(hc.OUT.is_file(), 'Full block certificate has not been issued')
    def test_full_certificate(self):
        report = read(hc.OUT)
        self.assertTrue(hc.verify(report))
        report['partial'] = True
        with self.assertRaises(ValueError):
            hc.verify(report)


if __name__ == '__main__':
    unittest.main()
