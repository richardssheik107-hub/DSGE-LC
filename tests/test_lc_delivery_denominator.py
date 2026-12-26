"""Independent arithmetic checks for the #491 paired growth decomposition."""
import unittest
from itertools import product

import numpy as np

from scripts.lc_evidence import delivery_denominator as d


class DeliveryDenominatorTest(unittest.TestCase):
    def test_denominator_only_reduces_growth(self):
        r = d.decomposition(15.,10.,15.,12.)
        self.assertAlmostEqual(r['change'],-.25)
        self.assertAlmostEqual(r['denominator'],-.25)
        self.assertEqual(r['numerator'],0.)
        self.assertLess(r['log_denominator'],0.)

    def test_swap_orders_is_antisymmetric(self):
        a = d.decomposition(26.,12.,25.,14.)
        b = d.decomposition(25.,14.,26.,12.)
        np.testing.assert_allclose(list(a.values()),-np.array(list(b.values())),atol=1.e-13,rtol=0.)

    def test_cancellation_and_share(self):
        row = dict(date='2024-08',design='i1_free_d4')
        row.update({key+'_slope':0. for key in d.TOTALS})
        for name in d.RATIOS:
            row.update({name+'_'+k:v for k,v in d.decomposition(6.,3.,12.,6.).items()})
        r = d.aggregate([row])
        for name in d.RATIOS:
            self.assertEqual(r[name]['small_change'],1)
            self.assertEqual(r[name]['near_cancellation'],1)
            self.assertAlmostEqual(r[name]['median_abs_share'],.5)
            self.assertEqual(r[name]['same_direction'],0)

    def test_differing_branch_or_physical_opening_rejected(self):
        rows = [dict(parent=str(i),branch=str(j)) for i,j in product(range(8),range(8))]
        self.assertIs(d.branch_table(rows,1),rows)
        with self.assertRaisesRegex(ValueError,'ordered branches'):
            d.branch_table(list(reversed(rows)),1)
        low = dict(status='accepted',layer='0',opening='1',balance='2024-08')
        high = dict(low,opening='2')
        with self.assertRaisesRegex(ValueError,'physical opening'):
            list(d.paired(low,high,[],[],1.))


if __name__=='__main__':
    unittest.main()
