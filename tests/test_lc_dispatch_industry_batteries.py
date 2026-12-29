import unittest
import numpy as np
from scripts.lc_evidence import dispatch_industry_batteries as b


class ShipmentClock(unittest.TestCase):
    def test_no_change(self):
        x=np.tile(np.array([10.,50.]),(2,2,1))
        z=b.compare(x,np.zeros_like(x),np.array([[31,30],[31,30]]))
        for key in z:
            np.testing.assert_allclose(z[key],0.,atol=1.e-13)

    def test_denominator(self):
        x=np.tile(np.array([10.,50.]),(2,2,1))
        x[1,0]*=1.2
        z=b.compare(x,np.full_like(x,.05),np.ones((2,2)))
        self.assertGreater(z['daily'][0],0.)
        self.assertLess(z['share'][0],0.)
        self.assertAlmostEqual(z['share'][1],0.)

    def test_sign_against_prior(self):
        x=np.tile(np.array([10.,50.]),(2,2,1))
        x[0,0,0]*=1.5
        z=b.compare(x,np.full_like(x,.05),np.ones((2,2)))
        self.assertLess(z['daily'][2],0.)
        self.assertLess(z['share'][2],0.)

    def test_narrow_only(self):
        z={k:dict(share=[.1,.2,.3],daily=[.1,.2,.3]) for k in ('mid','qtr','cumulative')}
        z['qtr']['daily']=[-.01,.1,.2]
        self.assertTrue(b.assessment(z)['march'])
        self.assertFalse(b.assessment(z)['broad'])
