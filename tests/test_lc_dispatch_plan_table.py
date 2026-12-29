import unittest

import numpy as np

from scripts.lc_evidence import dispatch_plan_table as m


class PlanTableTests(unittest.TestCase):
    def setUp(self):
        self.w = np.ones((1, 8))/8
        self.low = self.w*0
        self.high = self.w*16
        self.plan = np.array([[1., 1., 1.1], [1., 1., 1.1]])

    def test_individual_and_simultaneous_differ(self):
        # Every child can hit 1.1, but the common plan is 1.0.
        self.assertEqual(m.count_bound(self.w, self.low, self.high, self.plan)[0], 7)
        self.plan[1, 1] = 1.1
        self.assertEqual(m.count_bound(self.w, self.low, self.high, self.plan)[0], 8)

    def test_weighted_plan_not_weighted_counts(self):
        w = self.w.copy()
        w[0] = [.4, .1, .1, .1, .1, .1, .05, .05]
        self.plan[:, 2] = 1.5
        # Seven hits must leave the high-weight child out.
        self.assertEqual(m.count_bound(w, self.low, self.high, self.plan)[0], 7)
        scores = np.array([[8, 1, 1, 1, 1, 1, 1, 1]])
        # A smaller subset wins. Include .4 and two .05 plus one .1.
        self.assertEqual(m.count_bound(w, self.low, self.high, self.plan, scores)[0], 11)
        with self.assertRaises(ValueError):
            m.count_bound(w, self.low, self.high, self.plan, scores+1)

    def test_nonhit_upper_and_lower(self):
        # A common plan cannot exceed all installed ceilings or fall below all batches.
        self.plan[:, 1] = 2.1
        self.assertEqual(m.count_bound(self.w, self.low, self.high, self.plan)[0], 0)
        self.plan[:, 1] = .4
        self.assertEqual(m.count_bound(self.w, self.low+.6, self.high, self.plan)[0], 0)

    def test_own_route_maxima_and_remaining_children(self):
        active = np.zeros((1,8,3))
        active[0,0,0] = .5
        active[0,1,1] = .3
        toll = np.full((1,8), .2)
        self.plan[:, 2] = .65
        baseline, gaps = m.slots(self.w, toll, active, self.plan, 1.2)
        self.assertAlmostEqual(baseline[0], .8)
        # Each nonhit needs own capacity (1-.65/8)/(7/8)-.2 = .85.
        np.testing.assert_allclose(gaps[:,0,0], [0., .05, -.16, -.11], atol=1.e-14)
        self.plan[:, 2] = 1.5
        _, gaps = m.slots(self.w, toll, active, self.plan, 1.)
        self.assertAlmostEqual(gaps[1,0,0], .5)

    def test_shared_calendar_denominator(self):
        self.assertEqual(m.ratio('2025-02','2025-03'), 1.)
        self.assertEqual(m.ratio('2025-03','2025-03'), 31/28)
        self.assertEqual(m.ratio('2026-02','2026-02'), 28/31)
        self.assertEqual(m.ratio('2026-02','2026-03'), 1.)
        self.assertEqual(m.ratio('2026-03','2026-04'), 30/28)

    def test_same_prefix_both_periods(self):
        # Distinct first and second minima are not jointly available.
        a = np.ones((4,1,8))
        b = np.ones((4,1,8,8))
        a[:,:,0] = -1.
        b[:,:,1,:] = -1.
        row = m.record((np.array([1]), self.low, a), (self.low, self.low, b))
        self.assertEqual(row['minimum'], dict.fromkeys(m.GAPS, 1.))

    def test_registered_release(self):
        body = m.read(m.PUBLIC)
        m.verify(body)
        self.assertEqual(body['single']['totals']['addresses'], 1856)
        self.assertEqual(body['double']['totals']['addresses'], 13824)
        self.assertEqual(body['double']['excluded']['calendar_joint'], ['2025-02'])
        self.assertEqual(body['single']['excluded']['joint'], list(m.EVENTS))
        body['double']['counts']['2025-02'] += 1
        with self.assertRaises(ValueError):
            m.verify(body)


if __name__ == '__main__':
    unittest.main()
