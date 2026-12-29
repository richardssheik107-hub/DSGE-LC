import unittest

import numpy as np

from scripts.lc_evidence import dispatch_hours_reset as meter


class ResetAuditTests(unittest.TestCase):
    def test_common_innovations_match_calendar_month_not_branch_position(self):
        a=[(1,2,6),(0,2,4)]
        b=[(6,),(4,)]
        same=meter.checked_mask("2025-12","2026-02","2026-03",a,b)
        np.testing.assert_array_equal(same,np.eye(2,dtype=bool))

    def test_shared_two_months_require_both_signs(self):
        a=[(1,2),(6,2),(1,7)]
        b=[(1,2),(1,7)]
        np.testing.assert_array_equal(meter.checked_mask("2025-12","2025-12","2026-02",a,b),
                                      [[True,False],[False,False],[False,True]])

    def test_same_anchor_is_scale_placebo(self):
        a=np.asarray([[2,3],[4,5]])
        b=np.asarray([[3,4],[8,9]])
        common, denominator, conversion=meter.convert_pair(a,b,2,100,100)
        np.testing.assert_array_equal(common,denominator)
        np.testing.assert_array_equal(common,conversion)

    def test_different_tonne_conversion_is_not_denominator_change(self):
        a=np.asarray([[1,2]])
        b=np.asarray([[1,2]])
        common, denominator, conversion=meter.convert_pair(a,b,1,80,100)
        np.testing.assert_array_equal(common,[[[0.,0.]]])
        np.testing.assert_array_equal(denominator,common)
        np.testing.assert_array_equal(conversion,[[[.25,.5]]])

    def test_joint_gate_keeps_a_single_pair(self):
        delta=np.zeros((1,2,len(meter.NAMES)))
        delta[0,0,0]=.02
        delta[0,1,1]=.03
        got=meter.reduce(delta,np.ones((1,2),dtype=bool))
        self.assertEqual(got["minimum"][:2],[0.,0.])
        self.assertAlmostEqual(got["joint"]["observed_scope"]["minimum"],.02)
        self.assertEqual(got["joint"]["observed_scope"]["within_1pct"],0)

    def test_common_tonne_difference_rethresholds_when_denominator_changes(self):
        d1,d2,d3=meter.convert_pair([[1]],[[1.02]],1,100,300)
        self.assertGreater(d1.item(),.01)
        self.assertLess(d2.item(),.01)
        self.assertGreater(d3.item(),d1.item())


if __name__=="__main__":
    unittest.main()

