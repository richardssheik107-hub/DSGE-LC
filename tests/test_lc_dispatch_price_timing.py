import unittest
import numpy as np
from scripts.lc_evidence import dispatch_price_timing as t


class PriceTimingTest(unittest.TestCase):
    def test_gap_is_not_one_month(self):
        dates=['2024-12','2025-01','2025-02','2025-03','2025-05','2025-06','2025-07']
        np.testing.assert_array_equal(t.triplets(dates),[[0,1,2],[1,2,3],[4,5,6]])
        with self.assertRaises(ValueError):
            t.triplets(dates[::-1])

    def test_same_triplet_and_direction(self):
        x=np.arange(22.)
        y=np.column_stack((x,-x,x*0.,x))
        s=t.compare(y,t.triplets(t.pool.DATES))
        for key in ('full',*t.LAGS):
            self.assertAlmostEqual(s[key]['pearson'],-1.)
            self.assertAlmostEqual(s[key]['spearman'],-1.)
            self.assertEqual(s[key]['calendar']['counts'],[22,0,0])
        self.assertEqual(s['groups']['up_down']['stock'],[0,21,0])

    def test_deleting_calendar_month_removes_adjacent_windows(self):
        w=t.triplets(t.pool.DATES)
        a=np.arange(22.)**2
        y=a[w[:,1]]
        x=a[w[:,0]]
        y[3]=1500.
        ref=t.deleted(x,y,w)
        expected=[t.corr(x[keep],y[keep]) for k in range(22)
                  for keep in [np.all(w!=k,axis=1)]]
        self.assertAlmostEqual(min(expected),ref['calendar']['low'])
        self.assertAlmostEqual(max(expected),ref['calendar']['high'])
        self.assertEqual(sum(ref['centers']['counts']),18)

    def test_no_missing_or_degenerate(self):
        for a in (np.ones(4),np.array([1.,2.,np.nan,4.])):
            with self.assertRaises(ValueError):
                t.corr(a,np.arange(4))
