from itertools import combinations
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_kernel_bound as bound


class Projection(unittest.TestCase):
    def test_no_payoff(self):
        self.assertIsNone(bound.tilt.nearest([.9,1.1],1.2,1.2))
        self.assertIsNone(bound.tilt.nearest([.9,1.1],1.,.99))
        with self.assertRaises(ValueError):
            bound.tilt.nearest([0.,1.1],1.,1.1)

    def test_constant_and_ties(self):
        r = bound.tilt.nearest([1.]*8,1.,1.)
        self.assertEqual(r['cv'],0.)
        w = bound.tilt.nearest([1.,1.,1.1,1.2],1.,1.)
        self.assertEqual(w['p'],[.5,.5,0.,0.])
        self.assertEqual(w['cv'],1.)

    def test_interior(self):
        r = bound.tilt.nearest([.9,1.1],.91,.95)
        self.assertAlmostEqual(r['value'],.95)
        self.assertAlmostEqual(r['cv'],.5)

    def test_narrow_tail(self):
        x = np.array([.95,.95002,1.,1.00001,1.01,1.015,1.02,1.02002])
        r = bound.tilt.nearest(x,.950005,.950005)
        np.testing.assert_allclose(r['p'],[.75,.25,0.,0.,0.,0.,0.,0.],atol=1.e-10)
        self.assertEqual(r['zeros'],6)

    def test_against_all_support_sets(self):
        x = np.array([.94,1.001,1.01,.98,1.04,1.07,.984,1.024])
        for q in [.942,.97,1.,1.055,1.069]:
            fits = []
            for k in range(2,9):
                for ids in combinations(range(8),k):
                    face = x[list(ids)]-q
                    w = np.linalg.lstsq(np.stack((np.ones(k),face)),[1.,0.],rcond=None)[0]
                    if w.min()>=-1.e-12:
                        fits.append(np.sqrt(8.*(w@w)-1.))
            r = bound.tilt.nearest(x,q,q)
            self.assertAlmostEqual(min(fits),r['cv'],places=11)

    def test_hedge_sign_and_variation(self):
        x = np.array([.9,1.1]*4)
        q = np.full(8,.125)
        a = bound.point(x,1.,[.97,1.03],q,np.log(1.02),0.)
        self.assertTrue(a['flags']['hedge'])
        self.assertFalse(a['flags']['cv'])
        a = bound.point(x,1.,[.97,1.03],q,np.log(1.04),0.)
        self.assertTrue(a['flags']['cone'])
        self.assertFalse(a['flags']['hedge'])
        a = bound.point(x,1.,[.97,1.03],q,.009,.01)
        self.assertTrue(all(a['flags'].values()))
