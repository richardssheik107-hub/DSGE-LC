"""Checks of the physical demand envelope independent of the private histories."""
import unittest
import numpy as np
from scipy.special import expit

from scripts.lc_evidence import dispatch_support_preferences as p


class DemandSupport(unittest.TestCase):
    t = np.array([.6,1.2,1.05,.9,1.1,.12,.02])

    def test_step_is_log_odds_not_level_difference(self):
        z = np.arange(8)[:,None]*.01+np.array([-.02,.02]*4)
        par,interval,step = p.supports(expit(z))
        self.assertAlmostEqual(step,.02)
        np.testing.assert_allclose(interval,[-.02,.09])
        np.testing.assert_allclose(par[30],[.01,.05])

    def test_truncated_tree(self):
        v = np.full(64,.4)
        with self.assertRaises(ValueError):
            p.supports(v)

    def test_interval_for_both_wage_directions(self):
        for b in (.92,1.12,1.35):
            t = self.t.copy()
            t[2] = b
            bound = p.envelope(t,-1.,.3)
            for z in np.linspace(-1.,.3,17):
                self.assertTrue(np.all(p.envelope(t,z,z,0.)<=bound))

    def test_constant_wage(self):
        t = self.t.copy()
        t[2] = t[1]**.6
        for z in (-3.,0.,1.):
            self.assertAlmostEqual(p.wage(t,z),t[1]**2)

    def test_integral_rejection(self):
        t = self.t.copy()
        t[0] = .22
        item = p.distance(t,2,np.array([-.15,.5]),.05)
        self.assertGreater(item['cells'],0)
        self.assertLess(item['upper'],-p.EPS)
        z = item['witness']
        self.assertGreater(p.envelope(t,z,z,0.)[2],-p.EPS)

    def test_feasible_lower_endpoint(self):
        self.assertEqual(p.distance(self.t,0,np.array([-1.,0.]),.05)['cells'],0)

    def test_empty_quotes_have_no_distance(self):
        self.assertIsNone(p.stats([]))

    def test_public(self):
        self.assertEqual(len(p.verify(p.read(p.PUBLIC))),4)
