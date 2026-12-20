"""Public data and synthetic checks for contract provenance and exposure timing."""
import unittest
from copy import deepcopy

from scripts.lc_evidence import order_timing as timing


class OrderTimingTests(unittest.TestCase):
    def test_snapshots(self):
        z=timing.read(timing.OUT)
        timing.validate(z)
        self.assertEqual(z['materiality']['2021']['common_months'],1)
        self.assertEqual(z['procurement']['active_count']['sy2_2022']['pending'],11)
        self.assertEqual(len(z['procurement']['contracts']),6)
        self.assertEqual(z['procurement']['face_less_receipts'],989)
        self.assertAlmostEqual(z['procurement']['receipts_2021_fraction'],2040.7/8511)

    def test_no_tonnage_from_other_columns(self):
        s=('1甲湖南裕能碳酸锂7,332万美元2021年3月已完成'
           '2乙四川裕能碳酸锂框架合同2021年12月履行中')
        a,b=timing.parse_page(s,'sy1',343,1,2)
        self.assertEqual((a['currency'],a['amount_10k']),('USD',7332))
        self.assertEqual((b['currency'],b['amount_10k']),('framework',None))
        self.assertNotIn('tonnes',a)
        with self.assertRaises(ValueError):
            timing.parse_page(s,'sy1',343,1,3)

    def test_day_uncertainty(self):
        self.assertEqual(timing.signing_span('2024-02'),('2024-02-01','2024-02-29'))
        self.assertEqual(timing.visible('2024-02-16 22:19','2024-02'),'unresolved')
        self.assertEqual(timing.visible('2024-02-16 22:19','2024-02-16'),'unresolved')
        self.assertEqual(timing.visible('2024-02-16 22:19','2024-02-17'),'earlier')
        self.assertEqual(timing.visible('2024-02-16 22:19','2024-02-15'),'later')

    def test_do_not_leak_inside_unknown_month(self):
        quotes=[(f'2024-{m:02d}-{d:02d}',p) for m,p in [(1,100),(2,10000),(3,110)]
                for d in range(1,11)]
        a=timing.returns(quotes,'2024-02')
        self.assertAlmostEqual(a['change_pct'],10)
        self.assertNotIn('2024-02',a['before']+a['after'])
        self.assertIsNone(timing.returns(quotes,'2024-01')['change_pct'])
        b=timing.uncertain_window(quotes,'2024-02')
        self.assertEqual(b['full_dates'],29)
        self.assertLess(b['low_exact_pct'],0)
        self.assertGreater(b['high_exact_pct'],10)

    def test_fail_closed_on_false_match(self):
        v=timing.read(timing.OUT)
        for key,new in [('signed','2020-07'),('seller','乙'),('tonnes',1499)]:
            z=deepcopy(v)
            z['procurement']['contracts'][0][key]=new
            with self.assertRaises(ValueError):
                timing.validate(z)
        self.assertIsNone(timing.SPEC['other'][-1]['actual_t'])


if __name__=='__main__':
    unittest.main()
