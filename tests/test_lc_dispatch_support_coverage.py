import unittest

import numpy as np

from scripts.lc_evidence import dispatch_support_coverage as unit


class Coverage(unittest.TestCase):
    def setUp(self):
        self.H = np.array([[.4,.4],[.38,.38],[.41,.41],[.3,.3]])

    def test_bound(self):
        m = unit.screen(self.H,.019,.99)
        self.assertGreater(m['minimum'],1.)
        self.assertAlmostEqual(m['extra'],.003,places=11)
        self.assertAlmostEqual(.99*.4-(1.-m['share'])*.38,.019,places=11)
        self.assertAlmostEqual(m['survival'],.9975,places=12)
        self.assertTrue(unit.screen(self.H,.019,1.)['covered'])

    def test_progression(self):
        gap = [.019,-.04,-.1]
        self.assertFalse(unit.marginal(self.H,gap,.99))
        self.assertTrue(unit.marginal(self.H,gap,1.))
        gap = [.012,-.012,-.1]
        self.assertTrue(unit.screen(self.H,gap[0],.99)['covered'])
        self.assertFalse(unit.marginal(self.H,gap,.99))

    def test_units_and_common_month(self):
        H = unit.use.bounds([400,380,410,300],0.)*400/1000
        np.testing.assert_allclose(H,self.H)
        for a in (.99,1.):
            gaps = (a*H[:-1,0]-H[1:,0])*.45
            self.assertTrue(unit.marginal(H,gaps,a))
            gaps[1] += .002
            self.assertFalse(unit.marginal(H,gaps,a))

    def test_public(self):
        self.assertEqual(len(unit.verify(unit.read(unit.PUBLIC))),4)
