"""Synthetic tests for fixed-calendar #815 two-month and first-month scores."""
import json
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_arrival_metrics as a


def make():
    # Basis remains at each quote-date level. The other fields accumulate.
    actual = np.array([[.03,.04,.020,.006],[.02,-.02,.03,.004]])
    truth = [actual.copy() for _ in a.DAYS]
    old = [np.broadcast_to(actual + np.array([.04,.05,.01,.006]),(n,2,4)).copy()
           for n in a.SIZES]
    new = [np.broadcast_to(actual,(n,2,4)).copy() for n in a.SIZES]
    return old,new,truth


class ArrivalMetricsTest(unittest.TestCase):
    def test_full_pass_and_independent_cumulative_energy(self):
        old,new,truth = make()
        result = a.compare(a.DAYS,old,new,truth)
        self.assertTrue(result['passed'])
        self.assertTrue(all(result['gates'].values()))
        self.assertEqual(tuple(result['windows']),a.DAYS)
        self.assertEqual(result['windows']['2026-03']['old']['first']['addresses'],512)
        first = result['windows'][a.DAYS[0]]
        changes = old[0][0]-truth[0]
        distance = np.linalg.norm(np.vstack([changes[0],np.r_[changes[:, :3].sum(0),changes[1,3]]]))
        self.assertAlmostEqual(first['old']['two_month']['four']['score'],distance)
        self.assertAlmostEqual(first['old']['two_month']['basis']['score'],np.linalg.norm(changes[:,3]))
        self.assertAlmostEqual(result['equal_window']['old']['first']['mae'][1],.05)
        self.assertEqual(result['address_change']['gained']['direction']['joint']['addresses'],sum(a.SIZES))
        self.assertEqual(result['address_change']['gained']['close']['joint']['equal_window_share'],1.)
        json.dumps(result,allow_nan=False)

    def test_first_month_is_deduplicated_and_windows_are_equal(self):
        old,new,truth = make()
        late = a.DAYS.index('2026-03')
        offsets = np.linspace(0.,.1,a.SIZES[late]//8)
        new[late][:,0,1] += offsets.repeat(8)
        out = a.compare(a.DAYS,old,new,truth)
        first = out['windows']['2026-03']['new']['first']
        self.assertEqual(first['addresses'],len(offsets))
        self.assertAlmostEqual(first['absolute_error'][1],.05)
        self.assertAlmostEqual(out['equal_window']['new']['first']['mae'][1],.05/5.)
        self.assertNotAlmostEqual(out['equal_window']['new']['first']['mae'][1],.05*a.SIZES[late]/sum(a.SIZES))

    def test_monthly_directions_and_band_use_the_original_levels(self):
        truth = np.array([[.01,.02,.01,.5*a.TIE],[.01,.02,.01,.2]])
        paths = np.broadcast_to(truth,(3,2,4)).copy()
        paths[0,0,3] = -a.TIE   # Both phase signs belong to the #708 zero bin.
        paths[0,1,0] = .02
        paths[1,1,0] = -.02
        paths[2,0,2] = .02001
        masks = a._months(paths,truth)
        np.testing.assert_array_equal(masks['direction']['joint'],[True,False,True])
        np.testing.assert_array_equal(masks['close']['joint'],[True,False,False])
        counts = a._counts(masks)
        self.assertEqual(counts['direction']['both_months'],[2,3,3,3])
        self.assertEqual(counts['close']['joint'],1)
        self.assertFalse(a._first(paths,truth)['direction'][3])

    def test_other_window_gains_do_not_replace_original_joint_hit(self):
        old,new,truth = make()
        old[0][1,1] = truth[0][1]
        old[0][:8,0] = truth[0][0]
        new[0][:,1,2] = -.001  # First window now loses the original hit.
        result = a.compare(a.DAYS,old,new,truth)
        self.assertFalse(result['passed'])
        self.assertFalse(result['gates']['original_joint_direction_kept'])
        self.assertFalse(result['gates']['original_joint_close_kept'])
        self.assertGreater(result['equal_window']['new']['monthly']['direction']['joint']['windows'],
                           result['equal_window']['old']['monthly']['direction']['joint']['windows'])
        change = result['windows'][a.DAYS[0]]['address_change']
        self.assertEqual(change['lost']['direction']['joint'],1)
        self.assertEqual(change['lost']['close']['joint'],1)

    def test_strict_changes_and_rejection_of_bad_input(self):
        old,new,truth = make()
        equal = a.compare(a.DAYS,new,new,truth)
        self.assertFalse(equal['passed'])
        self.assertFalse(equal['gates']['full_improved'])
        self.assertFalse(equal['gates']['stock_improved'])
        self.assertTrue(equal['gates']['basis_no_worse'])
        old[0][1,0,0] += .001
        with self.assertRaisesRegex(ValueError,'eight descendants'):
            a.compare(a.DAYS,old,new,truth)
        with self.assertRaisesRegex(ValueError,'calendar'):
            a.compare(tuple(reversed(a.DAYS)),old,new,truth)
        with self.assertRaisesRegex(ValueError,'all five'):
            a.compare(a.DAYS,old,new[:4],truth)


if __name__=='__main__':
    unittest.main()

