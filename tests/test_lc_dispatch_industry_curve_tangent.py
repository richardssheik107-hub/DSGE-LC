import unittest
import numpy as np

from scripts.lc_evidence import dispatch_industry_curve_tangent as t


class MarkedSensitivity(unittest.TestCase):
    def test_equal_consumption(self):
        x = np.arange(1.,9.)
        y = np.arange(1.,65.)
        z = t.claims(x,y,np.ones(8),np.ones(64),2.)
        np.testing.assert_allclose(np.exp(z[:,0]),x/x.mean(),atol=1.e-13)
        np.testing.assert_allclose(np.exp(z[:,1]),y.reshape(8,8).mean(1)/y.mean(),atol=1.e-13)

    def test_common_level(self):
        rand = np.random.default_rng(868)
        a,b,c,d = [np.exp(rand.normal(size=n)) for n in [64,512,64,512]]
        x = t.claims(a,b,c,d,1.9)
        y = t.claims(a*.3,b*2.,c*4.,d*.2,1.9)
        np.testing.assert_allclose(x,y,rtol=0.,atol=1.e-13)

    def test_separate_parents(self):
        a = np.repeat([1.,2.],8)
        b = np.repeat([2.,3.],64)
        np.testing.assert_allclose(t.claims(a,b,a,b,2.),0.,atol=1.e-14)

    def test_registration(self):
        self.assertEqual(t.NAMES[-1],'demand_sigma')
        self.assertEqual(len(t.NAMES)*len(t.STEPS),18)
        self.assertEqual(t.STEPS,(.001,.0005))
        self.assertEqual(len(t.OBS),10)
