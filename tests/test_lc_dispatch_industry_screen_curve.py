import unittest
import numpy as np

from scripts.lc_evidence import dispatch_industry_screen_curve as m


class IntegratedMoments(unittest.TestCase):
    def test_equivalent_pairwise(self):
        g = np.random.default_rng(869)
        dates = [1,2,4,5,6]
        x = [g.normal(size=(n,4)) for n in [64,512,64,512,64]]
        a = [g.normal(size=(len(v),3,4)) for v in x]
        z = m.exposure(x,a,dates)
        check = np.empty((3,4))
        for q in range(3):
            for j in range(4):
                check[q,j] = m.C.shared.exact([np.column_stack((v[:,j],u[:,q,j]))
                    for v,u in zip(x,a,strict=True)],dates)
        np.testing.assert_allclose(z,check,atol=1.e-13,rtol=0)

    def test_shared_displacement(self):
        x = [np.arange(64.).reshape(64,1)]*2
        d = [np.ones((64,2,1))]*2
        np.testing.assert_allclose(m.exposure(x,d,[10,11]),0.,atol=1.e-14)

    def test_proportional(self):
        x = [np.arange(64.).reshape(64,1),np.arange(512.).reshape(512,1)]
        d = [np.stack((-v,v),axis=1) for v in x]
        y = m.exposure(x,d,[10,11])
        np.testing.assert_allclose(y[0]/y[1],-1.)

    def test_collinear(self):
        v = m.geom(np.array([[1.,1.],[-3.,-3.]]))
        self.assertAlmostEqual(v['cos'],1.)
        self.assertLess(v['unit_ratio'],1.e-12)

    def test_active_set_veto(self):
        rows = [[.9,.1]]*18
        w = {'only':dict(slopes={'anchored':rows},step=[0.]*9)}
        f = m.flags(w,[1]+[0]*17)
        self.assertFalse(f[m.t.NAMES[0]]['eligible'])
        self.assertTrue(f[m.t.NAMES[-1]]['eligible'])
