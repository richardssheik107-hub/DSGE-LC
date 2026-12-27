"""Synthetic sign-support and truncated-bound tests for #644."""

from fractions import Fraction
import json
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_distribution_stock as stock


def panel(negative, flat, positive):
    x = np.zeros((negative+flat+positive,4))
    x[:negative,2] = -.07
    x[negative+flat:,2] = .09
    return x


class StockDistributionTest(unittest.TestCase):
    def test_equal_date_weights_across_depths_and_native_json_values(self):
        samples = [panel(32,16,16)]*11 + [panel(64,192,256)]*11
        actual = panel(9,2,11)
        threshold = stock.THRESHOLD
        actual[9:11,2] = [-threshold,threshold]
        actual[0,2] = np.nextafter(-threshold,-np.inf)
        actual[-1,2] = np.nextafter(threshold,np.inf)
        result = stock.check(samples,actual)
        self.assertEqual(result,dict(observed=[9,2,11],possible=[22,22,22],expected=[6.875,6.875,8.25],
                                     upper=.75,omitted=0))
        self.assertEqual(json.loads(json.dumps(result,allow_nan=False)),result)

    def test_truncation_uses_the_best_nonzero_number_omitted(self):
        samples = [panel(0,0,64)]*10 + [panel(63,0,1)]*12
        result = stock.check(samples,panel(11,0,11))
        self.assertEqual(result['possible'],[12,0,22])
        self.assertEqual(result['omitted'],10)
        self.assertEqual(result['upper'],12/64)

    def test_nonzero_ties_keep_the_first_omission_and_bound_clips_to_one(self):
        actual = panel(11,0,11)
        tied = stock.check([panel(32,0,32)]*11+[panel(64,0,0)]*11,actual)
        self.assertEqual((tied['upper'],tied['omitted']),(.5,0))
        certain = stock.check([panel(0,0,64)]*22,actual)
        self.assertEqual((certain['upper'],certain['omitted']),(1.,0))
        impossible = stock.check([panel(0,64,0)]*22,actual)
        self.assertEqual((impossible['upper'],impossible['omitted']),(0.,0))

    def test_nonbinary_bound_is_not_rounded_below_the_exact_upper(self):
        samples = [panel(63,0,1)]*12+[panel(64,0,0)]*10
        result = stock.check(samples,panel(11,0,11))
        self.assertEqual(result['omitted'],0)
        self.assertGreaterEqual(result['upper'],Fraction(3,176))
        self.assertLess(np.nextafter(result['upper'],0.).item(),Fraction(3,176))

    def test_incomplete_or_nonfinite_panel_fails_closed(self):
        samples = [panel(32,0,32)]*22
        actual = panel(11,0,11)
        for subset,obs in ((samples[:-1],actual),(samples,actual[:21]),(samples,actual.tolist())):
            with self.assertRaisesRegex(ValueError, 'monthly inventory panel'):
                stock.check(subset,obs)
        nonfinite = samples[0].copy()
        nonfinite[0,0] = np.nan
        for damaged in (panel(32,0,31),np.zeros((64,3)),np.zeros((64,4),dtype=complex),nonfinite):
            with self.assertRaisesRegex(ValueError, 'finite reduced support'):
                stock.check([damaged,*samples[1:]],actual)


if __name__ == '__main__':
    unittest.main()
