import unittest
import numpy as np
from scripts.lc_evidence import dispatch_industry_spot_leg as s


class SpotChecks(unittest.TestCase):
    def test_cpi(self):
        truth = np.array([[np.log(115/100)-.02,.1,-.01,np.log(113/115)]])
        legs = np.log(np.array([[113/101,115/102]]))-.02
        x = s.combine(100,115,101,102,113,115,.02,truth,legs)
        v = s.columns(x)[0]
        self.assertAlmostEqual(v[0]+v[1],v[2])
        self.assertAlmostEqual(v[1],.5*np.log((113*115/115**2)/(101*102/100**2)))

    def test_physical_binding(self):
        v = np.ones(6)
        m = np.ones((64,6)); m[:,1] -= .02
        hits = s.masks(v,m)
        self.assertTrue(hits['paC'].all())
        self.assertFalse(hits['prices_band'].any())
        self.assertTrue(hits['unrestricted_physical_prices_band'].all())

    def test_relative_exclusion(self):
        v = np.ones(6)
        m = np.ones((512,6))
        m[:,4] += .018
        m[:,5] -= .018
        hits = s.masks(v,m)
        self.assertTrue(hits['paC'].all())
        self.assertFalse(hits['prices_band'].any())
        self.assertFalse(hits['legs_close'].any())

    def test_linked(self):
        a = np.arange(64.).reshape(8,8)
        x = [np.column_stack((z.ravel(),(2*z).ravel())) for z in [a,a.T]]
        u,v = np.indices((8,8))
        v1 = np.array([((a[i,j]-a.T[j,k])**2)/4 for i,j in zip(u.ravel(),v.ravel()) for k in range(8)])
        self.assertAlmostEqual(s.linked(x,[1,2])[0,1],2*v1.mean())
