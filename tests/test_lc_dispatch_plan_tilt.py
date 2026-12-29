"""Synthetic distinctions between a producer plan and a physical mean."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_plan_tilt as audit


class PlanTilt(unittest.TestCase):
    def test_original_plan_first_order_condition_has_no_log_sign_restriction(self):
        q = np.broadcast_to(np.r_[np.full(4, .8), np.full(4, 1.2)], (3,8))
        w = np.repeat([[.1875,.0625],[.125,.125],[.0625,.1875]],4,axis=1)
        H = np.sum(w*q,axis=1)
        rows = audit.parent_terms(q,H,w,'A')
        np.testing.assert_array_equal(rows,audit.parent_terms(q,H,w,'B'))
        np.testing.assert_allclose(rows[:,2],-np.log(H),atol=1.e-14,rtol=0.)
        self.assertGreater(rows[0,4],0.)
        self.assertLess(rows[1,4],0.)
        self.assertLess(rows[2,4],0.)
        self.assertTrue((rows[:,5]<0.).all())

    def test_no_jensen_gap_for_constant_quantities(self):
        q = np.full((1,8),.9)
        h = np.array([.9])
        result = audit.parent_terms(q,h,np.full((1,8),.125),'B')
        np.testing.assert_allclose(result[0,2:],0.,atol=1.e-15,rtol=0.)
        with self.assertRaises(AssertionError):
            audit.parent_terms(q,np.array([1.]),np.full((1,8),.125),'B')

    def test_same_printed_plan_window_and_equal_month_weighting(self):
        observed = np.array([100.,97.,94.,1.,2.,.5])
        np.testing.assert_allclose(audit.announcement(observed),np.log([95./101.,99./99.]))
        first = np.tile([-.09,-.02,.07,.04,.03,-.04],(8,1))
        second = np.tile([-.02,.02,.04,.01,.03,-.01],(64,1))
        a,b = (audit.monthly(x,observed) for x in (first,second))
        self.assertEqual(a['inside'],[False,True])
        self.assertEqual(b['inside'],[True,False])
        combined = audit.aggregate((a,b))
        self.assertEqual((combined['parents'],combined['months']),(72,2))
        self.assertAlmostEqual(combined['mean']['tilt'],.055)
        self.assertEqual(combined['interval_hits'],[1,1])
        self.assertEqual(combined['distance_change'],[1,0,1])
        self.assertEqual(combined['positive_execution'],[2,0])

    def test_invalid_sibling_and_printing_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            audit.parent_terms(np.ones((1,7)),np.ones(1),np.ones((1,7))/7.,'A')
        with self.assertRaises(ValueError):
            audit.announcement([100.,96.,94.,1.,100.,.5])


if __name__ == '__main__':
    unittest.main()
