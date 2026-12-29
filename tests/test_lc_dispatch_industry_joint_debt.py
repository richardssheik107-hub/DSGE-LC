import unittest
import numpy as np

from scripts.lc_evidence import dispatch_industry_joint_debt as j


class JointDebtTests(unittest.TestCase):
    def test_price_both_rows(self):
        self.assertTrue(j.fixed_mu(.9,1.e-8,.900000015))
        self.assertFalse(j.fixed_mu(.9,1.e-8,.900000021))

    def test_unknown_old_face(self):
        floors = [-.1,-.2,-.3]
        a,b = j.budget_interval(.9,1.e-8,floors,-.2)
        self.assertLess(a,b)
        a,b = j.budget_interval(.9,1.e-8,floors,-.2,0.)
        self.assertGreater(a,b)
        a,b = j.budget_interval(.9,1.e-8,floors,.7)
        self.assertGreater(a,b)

    def test_signs(self):
        self.assertEqual(j.positive_range(.2,2.,-.5,-.5),(1.,2.))
        self.assertEqual(j.positive_range(.2,2.,.5,.5),(.2,1.))
        a,b = j.positive_range(.2,2.,0.,-1.)
        self.assertGreater(a,b)

    def test_weight_change(self):
        a = np.zeros((5,8))
        a[0,0],a[1,0] = 1.,-1.
        b = np.array([.5,-.5,0.,0.,0.])
        self.assertFalse(j.proportional(.99,1.01,np.full(8,.125),a,b))
        self.assertEqual(j.lp.certify(.99,1.01,a,b)['status'],'kept')
