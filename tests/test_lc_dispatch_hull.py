import unittest
import numpy as np
from scripts.lc_evidence import dispatch_hull as hull


class HullTests(unittest.TestCase):
    def test_conditional_kernel_matters(self):
        x=np.zeros((64,4))
        x[:,0]=np.tile([.02,-.02],32)
        result=hull.nested(x,np.array([.015,0.,0.,0.]))
        self.assertLess(result['free']['dist']['all'][1],1.e-8)
        self.assertGreater(result['parent']['dist']['all'][0],.01)

    def test_marginals_do_not_imply_joint_feasibility(self):
        x=np.array([[1.,0.,0.,0.],[0.,1.,0.,0.]])
        row=hull.fit(x,np.zeros(4))
        rec=hull.counts([row],.01)
        self.assertEqual(rec['all_marginal'],1)
        self.assertEqual(rec['additional_exclusions'],1)
        self.assertEqual(rec['joint']['pq'],[0,1,0])

    def test_convex_combination_is_not_one_branch(self):
        x=np.vstack([np.ones(4),-np.ones(4)])
        rec=hull.counts([hull.fit(x,np.zeros(4))],1.e-8)
        self.assertEqual(rec['joint']['all'],[1,0,0])
        self.assertEqual(rec['single'],0)

    def test_unresolved_cases_counted(self):
        r=dict(marginal=[0.]*4,single=1.,dist={k:[.009,.011] for k in hull.GROUPS})
        self.assertEqual(hull.counts([r],.01)['joint']['all'],[0,0,1])
        self.assertEqual(hull.counts([r],.01)['additional_exclusions'],0)

    def test_reject_nonfinite(self):
        with self.assertRaises(ValueError):
            hull.fit(np.array([[1.,0.,np.nan,0.]]),np.zeros(4))
