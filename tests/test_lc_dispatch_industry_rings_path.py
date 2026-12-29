import unittest
import numpy as np
from scripts.lc_evidence import dispatch_industry_rings_path as p


class SameConversion(unittest.TestCase):
    def test_scale_cannot_be_zero(self):
        L = np.array([4.,4.])
        ok,_ = p.intersection(np.array([[1.],[0.],[-1.]]),L,L,1.)
        self.assertEqual(ok.tolist(),[False,True,False])

    def test_marginal_scales_do_not_join(self):
        L = np.array([1.,3.,9.])
        b = np.array([[1.,1.],[1.,3.]])
        self.assertTrue(p.sign_cell(b,L,L,1.).all())
        ok,proof = p.intersection(b,L,L,1.)
        self.assertEqual(ok.tolist(),[False,True])
        self.assertEqual(proof['scale'],[2.])

    def test_one_middle_stock(self):
        b = np.array([[1.,1.,1.]])
        L = np.array([1.,2.,2.,7.])
        U = np.array([1.,5.,4.,7.])
        self.assertTrue(p.sign_cell(b,L,U,1.).all())
        ok,_ = p.intersection(b,L,U,1.)
        self.assertFalse(ok[0])

    def test_signed_changes_with_decay(self):
        b = np.array([[1.,-2.,3.]])
        t = [24.]
        for x in b[0]:
            t.append(.99*t[-1]+3.*x)
        L = np.array(t)
        ok,_ = p.intersection(b,L-1.e-3,L+1.e-3,.99)
        self.assertTrue(ok[0])

    def test_unknown_seller_direction(self):
        c = np.array([[1.,-1.],[1.,1.],[-1.,1.]])
        self.assertEqual(p.compatible(c,np.array([1,0])).tolist(),[True,True,False])
