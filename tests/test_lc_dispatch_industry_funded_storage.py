import unittest
import numpy as np
from scripts.lc_evidence.dispatch_industry_funded_storage import reached,bounds,masks


class Carry(unittest.TestCase):
    def test_open_sign(self):
        self.assertFalse(reached(1.,1.,.001))
        self.assertFalse(reached(1.,1.,-.001))
        self.assertTrue(reached(.5,1.2,.001))
        self.assertTrue(reached(0.,np.inf,0.))

    def test_negative_endpoint(self):
        self.assertFalse(reached(-1.,0.,-.01))
        self.assertTrue(reached(-.1,1.,-.01))

    def test_service(self):
        z = np.ones(2)
        pieces = (z,-.02*z,.01*z,0.*z,np.array([0.,1.]),z,0.)
        lo,hi,weak = bounds(pieces,z,.8,1.)
        np.testing.assert_allclose(lo,.99)
        np.testing.assert_allclose(hi,1.24)
        self.assertEqual(weak[0],0.)
        self.assertLess(weak[1],.98)

    def test_same_address(self):
        y = np.full(6,.02)
        x = np.repeat(y[None,:],2,axis=0)
        x[0,2] = -.02
        x[1,3] = -.02
        v = np.array([1.02,.98])
        z = masks(y,x,v,v,np.zeros(2))
        self.assertTrue(z['widened'].any())
        self.assertFalse(z['scaled'].any())
        self.assertFalse(z['raw'].any())
