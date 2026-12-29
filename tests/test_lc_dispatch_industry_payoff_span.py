import unittest

import numpy as np

from scripts.lc_evidence import dispatch_industry_payoff_span as s


class Support(unittest.TestCase):
    def test_both_pass_separately(self):
        q = np.array([[.5,1.6,1.,1.,.7,.8,1.2,1.3]])
        keep,radius = s.span(q)
        self.assertEqual(keep.tolist(),[[True,True,False]])
        self.assertEqual(radius[0,:2].tolist(),[0.,0.])
        expected = -np.log(.8/1.2+2*s.T)
        self.assertLessEqual(radius[0,2],expected)
        self.assertAlmostEqual(radius[0,2],expected,places=9)

    def test_no_independent_numerator(self):
        q = np.array([[.5,1.6,1.,1.,.8,.9,1.7,1.8]])
        keep,radius = s.span(q)
        self.assertEqual(keep.tolist(),[[True,False,False]])
        self.assertGreater(radius[0,2],radius[0,1])

    def test_uniform_rescale(self):
        q = np.array([[1.,1.,1.,1.,1.12,1.15,1.12,1.15]])
        keep,radius = s.span(q)
        self.assertFalse(keep.any())
        self.assertAlmostEqual(radius[0,0],np.log(1.12-s.T),places=9)
        self.assertAlmostEqual(radius[0,2],radius[0,0],places=9)

    def test_unit_return(self):
        q = np.array([[1.,1.,.1,.4,1.,1.,1.,1.]])
        keep,radius = s.span(q)
        self.assertTrue(keep.all())
        self.assertFalse(radius.any())

    def test_flat(self):
        a,b = s.growth(0.)
        self.assertEqual((a,b),(-1.e-10,1.e-10))
        self.assertTrue(s.growth(.002)[0]>0.)
        self.assertTrue(s.growth(-.002)[1]<0.)
