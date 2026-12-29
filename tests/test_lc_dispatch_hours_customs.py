"""Synthetic checks on gross trade conservation and joint-window support."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_hours_customs as c


class TestTradeTiming(unittest.TestCase):
    def setUp(self):
        self.baseline = dict(i=np.array([5.,7.]),x=np.array([1.,3.]))
        self.adjacent = dict(i=np.array([2.,4.]),x=np.array([6.,8.]))

    def test_same_source_missing_exterior_month(self):
        source = dict(m1=dict(i=5,x=7),m3=dict(i=2,x=1))
        self.assertIsNone(c.external_months(source,("m1","m2")))
        self.assertEqual(c.external_months(source,("m1","m3")),dict(i=[5,2],x=[7,1]))
        book = c.cap_scenarios(self.baseline,None)
        self.assertIsNone(book["adjacent_both"])
        self.assertIsNone(book["adjacent_import"])
        self.assertEqual(book["within_both"]["x"][1],4.)

    def test_caps_share_union_and_keep_flows_separate(self):
        book = c.cap_scenarios(self.baseline,self.adjacent)
        local,total = book["adjacent_both"]["x"]
        np.testing.assert_array_equal(local,[10.,12.])
        self.assertEqual(total,18.)
        np.testing.assert_array_equal(book["adjacent_import"]["x"][0],[1.,3.])
        self.assertAlmostEqual(c.discounted_trade(local,total),12.+.99*6.)
        np.testing.assert_array_equal(book["within_both"]["i"][0],[12.,12.])
        self.assertEqual(book["within_both"]["i"][1],12.)
        with self.assertRaises(ValueError):
            c.cap_scenarios(self.baseline,dict(i=[1.,1.],x=[-1.,1.]))

    def test_pickup_total_prevents_double_use_of_a_month(self):
        # Each month must export 2.5. The original two caps are 1 and 3.
        # Either month alone could use 2.5 after pooling, but both cannot.
        rows = np.zeros((1,17,3))
        rows[0,:4] = [[0,1,0],[1,-1,0],[0,0,1],[1,0,-1]]
        rows[0,8,0],rows[0,14,0] = -1.5,.5
        options = c.cap_scenarios(self.baseline,self.adjacent)
        base = options["baseline"]
        no_sum_guard = rows.copy()
        no_sum_guard[:,8,0] += 3.
        no_sum_guard[:,14,0] += 1.
        self.assertEqual(c.vertex_count(no_sum_guard),1)
        self.assertEqual(c.vertex_count(c.pickup_halfspaces(rows,options["within_export"],base,1.)),0)
        self.assertEqual(c.vertex_count(c.pickup_halfspaces(rows,options["adjacent_export"],base,1.)),1)
        # Unlimited gross caps still cannot make a mandatory negative export positive.
        rows[0,7,0] = -.5
        self.assertEqual(c.vertex_count(c.pickup_halfspaces(rows,base,base,1.,unlimited=True)),0)

    def test_import_only_changes_total_use_upper_side(self):
        x = np.array([[20.,10.,5.],[20.,10.,5.],[20.,10.,5.]])
        h = np.zeros_like(x)
        options = c.cap_scenarios(self.baseline,self.adjacent)
        lo,hi,*_ = c.use_bounds(x,h,options["baseline"])
        lo_i,hi_i,*_ = c.use_bounds(x,h,options["adjacent_import"])
        lo_x,hi_x,*_ = c.use_bounds(x,h,options["adjacent_export"])
        np.testing.assert_array_equal(lo,lo_i)
        np.testing.assert_array_equal(hi,hi_x)
        self.assertTrue(np.all(hi_i > hi) and np.all(lo_x < lo))

    def test_joint_use_cannot_choose_a_separate_unit_by_month(self):
        flow = np.array([[1.,1.],[1.,2.]])
        # Both months can pass individually on the first address at different
        # opening scales. Only the second can use one opening unit for both.
        lo = np.array([10.,20.,20.])
        hi = np.array([10.5,21.,40.])
        result = c.use_addresses(flow,(lo,hi,9.,22.))
        np.testing.assert_array_equal(result,[False,True])

    def test_summary_distinguishes_missing_from_a_failed_window(self):
        def row(known,passed,same):
            base = {s:0 for s in c.SCENARIOS}
            base["adjacent_both"] = passed if known else None
            return dict(same_print=same,pickup={**base,"unlimited":1},total_use=base)
        summary = c.summarize({"five_early":[row(False,0,True),row(True,0,True),row(True,4,False)]})
        self.assertEqual(summary["total_use_prior_failures"],dict(outside_missing=1,still_failing=1,
                         newly_supported=1,newly_supported_addresses=4))
        self.assertEqual(summary["groups"]["five_early"]["pickup"]["adjacent_both"],dict(
            evaluated=2,evaluated_same_stock_print=1,passing=1,passing_same_stock_print=0))


if __name__ == "__main__":
    unittest.main()
