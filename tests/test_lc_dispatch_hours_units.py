import unittest
import numpy as np
from scripts.lc_evidence import dispatch_hours_units as d


class Units(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[100.,50,50,0,0]]*3)
        self.q = np.ones((1,3))
        self.u = self.q*d.A

    def data(self):
        return d.boxes(self.x,np.zeros_like(self.x),True)

    def test_loss_and_scale(self):
        data = self.data()
        np.testing.assert_allclose(d.ratio_box(data,self.q,self.u),[[1,1]])
        self.assertTrue(d.anchored(data,self.q,self.u,0)[1][0])
        np.testing.assert_allclose(d.ratio_box(data,self.q,self.u/2),[[2,2]])
        self.assertFalse(d.anchored(data,self.q,self.u/2,0)[1][0])

    def test_shared_midpoint(self):
        # At beta=1 both dates separately admit a different middle stock.
        h = np.zeros_like(self.x)
        h[1,1] = 10
        data = d.boxes(self.x,h,False)
        u = self.u+.05
        a,b = d.ratio_box(data,self.q,u)[0]
        self.assertLess(b,1.)
        self.assertAlmostEqual(a,b)
        self.assertFalse(d.direct(data,self.q[0],u[0],1.,None))

    def test_separate_rescaling(self):
        q = np.array([[1.,2.,.5]])
        data = self.data()
        np.testing.assert_allclose(d.ratio_box(data,q,d.A*q),[[1.,1.]])
        self.assertFalse(d.anchored(data,q,d.A*q,.01)[0][0])

    def test_band(self):
        q = self.q.copy()
        q[0,2] += .009
        self.assertFalse(d.anchored(self.data(),q,self.u,0)[1][0])
        self.assertTrue(d.anchored(self.data(),q,self.u,.01)[1][0])

    def test_disjoint_histories(self):
        self.assertEqual(d.intersect([[[0.,1.],[2.,3.]],[[1.2,1.9]]]),[])
        self.assertEqual(d.intersect([[[0.,1.],[2.,3.]],[[1.,2.]]]),[[1.,1.],[2.,2.]])

    def test_independent_lp(self):
        rng = np.random.default_rng(902)
        for _ in range(25):
            x = self.x.copy()
            x[1:,[3,4]] = rng.uniform(0,10,(2,2))
            x[:,1] += rng.uniform(-8,8,3)
            data = d.boxes(x,np.ones_like(x)*.5,True)
            q = np.array([[1.,*rng.uniform(.98,1.02,2)]])
            u = np.array([[1.,*rng.uniform(.9,1.1,2)]])
            d.part(data,q,u,True)
            a,b = d.ratio_box(data,q,u)[0]
            for beta in (.9,1.,1.1):
                self.assertEqual(d.direct(data,q[0],u[0],beta,None),a<=beta<=b)
