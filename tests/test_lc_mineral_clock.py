"""Portable checks for post-control pricing dates and conditional stock comparisons."""
import unittest

import numpy as np

from scripts.lc_evidence import mineral_clock as mc
from scripts.lc_evidence.record import read


class MineralClock(unittest.TestCase):
    def test_origin_and_year_end(self):
        lots = [dict(date='2025-11-27',first='2026-01-02',last='2026-02-28'),
                dict(date='2025-12-01',first='2026-01-03',last='2026-02-23')]
        support = mc.routing(lots)
        self.assertEqual([r['lag'] for r in support],[[2,3],[1,2]])
        self.assertEqual([r['calendar'] for r in support],[[1,2],[1,2]])
        # An open November balance can no longer be priced in December.
        v = mc.timing_gap(support,[50.,50.],'since_control_012')
        np.testing.assert_allclose(v['share'],[.25,.75,0.,0.])
        self.assertAlmostEqual(v['moved'],0.)

    def test_inseparable_dates_without_point_weights(self):
        support = [dict(cohort=0,calendar=[1],lag=[1]),
                   dict(cohort=0,calendar=[1,2,3],lag=[1,2,3]),
                   dict(cohort=0,calendar=[3],lag=[3])]
        v = mc.timing_gap(support,[50.,30.,20.],'calendar_123')
        self.assertEqual(v['deficient_set'],[1])
        self.assertAlmostEqual(v['moved'],1/6)
        self.assertGreater(v['robust_lower'],.166)
        self.assertLess(v['robust_lower'],v['moved'])

    def test_cut_can_require_multiple_months(self):
        v = mc.timing_gap([dict(cohort=0,calendar=[1,2],lag=[1,2])],[100.],'calendar_123')
        self.assertEqual(v['deficient_set'],[1,2])
        self.assertAlmostEqual(v['moved'],1/3)

    def test_wet_tonnes_are_not_unconditional_costs(self):
        z = mc.wet_split([2.,5.],[2.,10.],4.,3.)
        self.assertTrue(5.9<z['initial_lower']<6.)
        self.assertTrue(2.9<z['outside_value']<3.)
        self.assertTrue(1.4<z['outside_t_if_cost_floor']<1.5)
        generous = mc.wet_split([2.,5.],[2.,10.],4.,20.)
        self.assertEqual(generous['outside_value'],0.)
        self.assertEqual(generous['outside_t_if_cost_floor'],0.)

    def test_published(self):
        z = mc.validate(read(mc.OUT))
        w = z['window']['wet_t']
        self.assertAlmostEqual(w['printed_sum'],50440.17)
        self.assertGreater(w['lag']['third_or_later'][0],.328)
        self.assertLess(w['lag']['single'][1][1],.183)
        self.assertGreater(w['tests'][0]['robust_lower'],.4206)
        self.assertGreater(w['tests'][1]['robust_lower'],.2247)
        self.assertGreater(w['tests'][2]['robust_lower'],.1563)
        self.assertGreater(z['stock']['split_lower'][0]['outside_value'],3741.5)
        self.assertEqual(z['contracts']['terms'][1]['range'],[48000,72000])
        self.assertAlmostEqual(z['contracts']['purchases_cny']/1.e4,37392.484,places=3)


if __name__=='__main__':
    unittest.main()
