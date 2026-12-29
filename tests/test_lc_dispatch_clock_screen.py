import unittest

import numpy as np

from scripts.lc_evidence import dispatch_clock_screen as c


class TestClock(unittest.TestCase):
    def test_inside(self):
        r = c.rowdist(np.array([1.,2.]),np.array([1.,-1.]),np.array([1.5,1.5]))
        np.testing.assert_allclose(r,[-.51,-.01,-.01])

    def test_signed_support(self):
        x,y = np.array([1.,2.]),np.array([-1.,.1])
        a,b,z = c.rowdist(x,np.array([.1,0.]),y)
        self.assertIsNone(z)
        self.assertLess(a,b)

    def test_common_step(self):
        a,b,z = c.rowdist(np.ones(2),np.ones(2),np.array([1.,2.]))
        np.testing.assert_allclose([a,b,z],[-.01,.49,.49])

    def test_endpoint(self):
        a,b,z = c.rowdist(np.ones(2),-np.ones(2),np.zeros(2),.5)
        self.assertIsNone(z)
        np.testing.assert_allclose([a,b],[.49,.49])

    def test_sign_switch(self):
        x = np.array([.2,1.])
        y = np.array([-.01,1.])
        a,b,z = c.rowdist(x,np.array([-.4,1.]),y)
        self.assertGreater(z,b)
        self.assertLess(a,b)
        self.assertAlmostEqual(z,.49)

    def test_forward(self):
        for k in range(5):
            h = .001
            result = c.local.forward(*[(j*h)**k for j in range(5)],h)
            self.assertAlmostEqual(result,float(k==1))

    def test_release(self):
        for h in (0.,.4,1.):
            d,s = c.local.m.release(3.,.1,h,.99)
            self.assertAlmostEqual(3.099,d+s)
            self.assertAlmostEqual(s,h*3.)

    def test_fixed_joint(self):
        y = np.zeros(6)
        x = np.ones((64,6))
        x[0,:4] = 0.
        x[1,[1,2,4,5]] = 0.
        r = c.gaps(x,x*0.,y)
        self.assertEqual(r['core']['one_h'],-.01)
        self.assertEqual(r['stock_strip']['one_h'],-.01)
        self.assertIsNone(r['together']['sign_closure'])
        self.assertEqual(r['together']['one_h'],.99)

    def test_scores(self):
        x = np.ones((64,21))
        r = c.outcomes(x,np.zeros_like(x),np.ones(6))
        np.testing.assert_allclose(r['slopes'],np.zeros((2,12)))

    def test_public(self):
        c.verify(c.read(c.PUBLIC))
