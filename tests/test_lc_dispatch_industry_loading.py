import unittest

import numpy as np
from scripts.lc_evidence import dispatch_industry_loading as v


class RouteComparisons(unittest.TestCase):
    def test_common_shift(self):
        x = np.array([[1.,2.,4.],[.9,2.1,4.]])
        d,n,r = v.compare(x+3,x[0],x[0])
        np.testing.assert_allclose(d,[0.,.1],atol=1.e-14)
        self.assertEqual((n,r.tolist()),(3,[True,True]))

    def test_cross_reference(self):
        # Line 3 marginally fits either line but cannot take both values.
        e,n,r = v.compare(np.zeros((1,3)),np.array([1,3,0]),np.array([2,4,5]))
        self.assertEqual((e[0],n,bool(r[0])),(.5,1,False))

    def test_rank_is_informative(self):
        z = np.zeros((4,3))
        self.assertFalse(v.compare(z,-np.ones(3),np.ones(3))[2].any())

    def test_double_use_of_rate(self):
        q = np.array([[10000.]*3,[10000.]*3])
        u = np.ones((2,3))*50
        p = {k:np.ones((1,2,3)) for k in v.original.FIELDS}
        p['q'][0,1,0] *= 1.01
        z = v._series(v.diagnostic(p,q,u,.5))
        self.assertTrue(z['load_inconsistent'][0])
        self.assertFalse(z['load_joint'][0])

    def test_day_effects(self):
        x = np.array([[100.,50.,75.],[100.,60.,90.]])
        a,b = v.growth(x,0.)
        ex = (x[1]/28)/(x[0]/31)
        self.assertAlmostEqual(v.compare(np.log(ex[None,:]),a,b)[0][0],0.)
