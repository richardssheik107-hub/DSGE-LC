"""Synthetic #935 unit checks. No private files or equilibrium calls."""
import unittest
import numpy as np

from scripts.lc_evidence import dispatch_formula_anchor as f


class Anchor(unittest.TestCase):
    def test_ratio_of_monthly_means(self):
        salt,ratio = f.monthly([(10,5),(20,20)])
        self.assertEqual(salt,15)
        self.assertAlmostEqual(ratio,1.2)
        self.assertNotEqual(ratio,1.5)
        with self.assertRaises(ValueError):
            f.monthly([(1.,1.),(2.,0.)])

    def test_fixed_median_and_unavailable_cases(self):
        data = dict.fromkeys(f.prices.CAL,10.)
        for j,m in enumerate(f.TRAIN):
            data[m] = 2. if j<26 else 3.
        a = f.anchor(data,.2,.3)
        self.assertEqual(a['share'],.625)
        self.assertEqual(len(a['ratio']),13)
        self.assertTrue(all(m not in a['ratio'] for m in (*f.CASES,'2025-04','2024-07')))
        data['2025-09'] = .01
        self.assertEqual(f.anchor(data,.2,.3)['share'],a['share'])
        data['2025-10'] = 2.
        with self.assertRaises(ValueError):
            f.anchor(data,.2,.3)

    def test_boundary_keeps_negative_room(self):
        g = f.costs([1.,4.,5.],.2,.3)
        self.assertEqual(g['months'],3)
        self.assertEqual(g['high']['no_room'],2)
        self.assertEqual(g['low']['no_room'],1)
        self.assertLess(g['mid']['room'][0],0.)
        self.assertEqual(g['equal_shadow'],1)
        with self.assertRaises(ValueError):
            f.anchor(dict.fromkeys(f.prices.CAL,5.),.2,.3)

    def test_material_valuation_and_zero_urgency(self):
        x = np.array([[3.,2.,2.,3.],[3.,2.,2.,2.]])
        a = f.valuation(x,.20,.30,.35)
        self.assertEqual(a['n'],2)
        self.assertEqual((a['compatible'],a['relaxed']),(1,2))
        np.testing.assert_allclose(a['pooled'],[.25,.25,.25])
        self.assertAlmostEqual(a['old_spot'][0],1/6)
        with self.assertRaises(ValueError):
            f.valuation(np.array([[2.,3.,5.,4.]]),.2,.3,.4)

    def test_address_overlap_and_fallback(self):
        from scripts.lc_evidence.delivery_previous_survey import month_offset
        pairs = [[m,month_offset(m,1)] for m in f.original.book.DAYS]
        lengths = [4096 if m=='2026-03' else 512 for m,n in pairs]
        panel = dict(month=np.array(pairs),offset=np.cumsum([0,*lengths]),x=np.ones((13824,2,7)))
        rows = f.addresses(panel)
        self.assertEqual(rows['2025-03'][1:],('2025-02','second'))
        self.assertEqual(sum(len(v[0]) for v in rows.values()),1280)
        panel['x'][1,0,2] = 0.
        with self.assertRaises(ValueError):
            f.addresses(panel)


if __name__=='__main__':
    unittest.main()
