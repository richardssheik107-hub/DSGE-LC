import unittest
import numpy as np
from scripts.lc_evidence import dispatch_industry_ranking as r


class OrderTest(unittest.TestCase):
    def test_six_classes(self):
        a = np.array([[1.,1.,1.],[1.,1.,2.],[2.,3.,4.]])
        p = r.admissible(a,a)
        self.assertEqual(p.sum(1).tolist(),[6,2,1])
        self.assertAlmostEqual(r.distribution(p)[0],(1/6+.5+1)/3)
        np.testing.assert_allclose(r.brier(r.UNIFORM),5/6)

    def test_compatible_order(self):
        q = r.admissible(np.array([[0,3,1]]),np.array([[1,4,6]]))
        self.assertFalse(q[0,r.ORDER.index((1,2,0))])
        self.assertTrue(q[0,r.ORDER.index((2,0,1))])

    def test_same_realization_in_loss_difference(self):
        m = np.eye(6)[0]
        x = dict(allowed=np.ones(6,dtype=bool),model=m,lag=m)
        s = r.bounds([x,x],'lag')
        self.assertEqual(s['difference'],[0.,0.])
        self.assertEqual(s['model'],[0.,2.])

    def test_point_score(self):
        x = dict(allowed=np.eye(6,dtype=bool)[0],model=np.eye(6)[0],lag=r.UNIFORM)
        self.assertAlmostEqual(r.bounds([x,x],'lag')['difference'][0],-5/6)
