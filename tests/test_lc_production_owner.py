"""Portable fixtures and invariants for the Jirui operating evidence."""
import copy
import unittest

from scripts.lc_evidence import production_owner as owner


class ProductionOwner(unittest.TestCase):
    def test_output_mode_and_sales_mode(self):
        row = dict(own=12,toll=20,own_sales=14,toll_sales=14,output=32,capacity=40,surplus_sales=3)
        v = owner.gap(row)
        self.assertEqual((v['own'],v['toll'],v['total']),(-2,6,4))
        self.assertTrue(v['opposite'])
        self.assertEqual(v['surplus_threshold'],5)
        self.assertEqual(row['own']+v['surplus_threshold'],row['own_sales']+row['surplus_sales'])
        with self.assertRaises(ValueError):
            owner.gap(dict(row,surplus_sales=15))
        with self.assertRaises(ValueError):
            owner.gap(dict(row,output=31))

    def test_total_and_components_after_expansion(self):
        a = dict(own=6,toll=2,output=8,capacity=10,price_wan=10)
        b = dict(own=7,toll=8,output=15,capacity=20,price_wan=14)
        v = owner.bridge(a,b)
        self.assertAlmostEqual(v['toll_increment'],6/7)
        self.assertAlmostEqual(v['own_pp']+v['toll_pp'],-5.)
        with self.assertRaises(ValueError):
            owner.bridge(a,dict(b,toll=4))

    def test_rounding_window_for_surplus(self):
        v = owner.surplus(100.,95.,85.,10.02)
        self.assertGreater(v['gap_min'],0.)
        self.assertAlmostEqual(v['gap_min'],10.015-100.005*.1001)
        self.assertEqual(owner.surplus(100.,95.,85.,10.01)['gap_min'],0.)
        with self.assertRaises(ValueError):
            owner.surplus(100.,84.,85.,1.)

    def test_recognition_in_leap_month(self):
        self.assertEqual(owner.timing('2024-01-31',2024,2),[1,29])
        with self.assertRaises(ValueError):
            owner.timing('2024-03-31',2024,2)

    def test_unique_table_row(self):
        pat = '总数'+owner.NUM*2
        self.assertEqual(owner.row('总数83.0227.56',pat),[83.02,27.56])
        with self.assertRaises(ValueError):
            owner.row('总数83.0227.56总数84.0227.56',pat)

    def test_summary_reconciliation(self):
        v = owner.validate(owner.read(owner.OUT))
        self.assertEqual(v['n_pages'],36)
        self.assertEqual([k for k,q in v['gaps'].items() if q['opposite']],['2022','2023H1'])
        self.assertGreater(v['expansion']['toll_increment'],.94)
        self.assertGreater(v['orders']['toll_loss_share'],v['orders']['toll_cost_share'])
        self.assertLess(v['gaps']['2022']['surplus_in_toll_sales'],.05)
        self.assertGreater(v['finance']['surplus_gross_fraction'],.59)
        for group,field in (('orders','toll_loss'),('stock_li','valuation_raw'),
                            ('finance','fee_gross_wan'),('expansion','delta')):
            edited = copy.deepcopy(v)
            edited[group][field] += 1
            with self.assertRaises(ValueError):
                owner.validate(edited)


if __name__=='__main__':
    unittest.main()
