import copy
import unittest

from scripts.lc_evidence import dispatch_industry_delivery as d


def toy(i=1, turnover=120, lo=100, hi=150, lots=1, minutes=True):
    day = f'2025-02-{i:02d}'
    bar = dict(h=hi,l=lo,c=120,v=lots,p=2,s=125)
    bins = [dict(high=hi,low=lo,vol=lots,amount=turnover,close=120)] if minutes else []
    return d.session(day,bar,(1200,lots,turnover,120),bins)


class DeliveryTests(unittest.TestCase):
    def test_amount_weighting(self):
        z = d.terminal([toy(i) for i in range(1,10)]+[toy(10,1400,lots=10)])
        self.assertEqual(z['delivery_vwap_clean'],2480/19)
        self.assertNotEqual(z['delivery_vwap_clean'],z['expiry_raw_settle'])

    def test_missing_is_not_zero(self):
        both = [toy(i) for i in range(1,10)]
        zero = d.session('2025-02-10',None,(900,0,0,0))
        z = d.terminal(both+[zero])
        self.assertEqual(z['tier'],'dual')
        self.assertEqual(z['zero_days'],1)
        self.assertIsNone(z['expiry_close'])
        with self.assertRaises(ValueError):
            d.terminal(both+[d.session(zero['day'],None)])
        missing = [d.session(r['day'],dict(h=150,l=100,c=120,v=1,p=1,s=130)) for r in both]
        g = d.terminal(missing+[d.session(zero['day'],None)])
        self.assertEqual(g['tier'],'incomplete')
        self.assertIsNone(g['conditional_vwap_low'])
        g = d.terminal(missing+[d.session(zero['day'],dict(h=150,l=100,c=120,v=1,p=1,s=130))])
        self.assertEqual(g['tier'],'daily_range')
        self.assertEqual(g['conditional_vwap_low'],100)
        self.assertIsNone(g['delivery_vwap_tape'])

    def test_daily_gate_is_separate(self):
        daily = [toy(i) for i in range(1,10)]
        z = d.terminal(daily+[toy(10,160)])
        self.assertTrue(z['whole_range_ok'])
        self.assertEqual(z['delivery_vwap_strict'],124)
        self.assertIsNone(z['delivery_vwap_clean'])
        z = d.terminal(daily+[toy(10,600)])
        self.assertFalse(z['whole_range_ok'])
        self.assertIsNone(z['delivery_vwap_strict'])
        z = d.terminal(daily+[toy(10,minutes=False)])
        self.assertEqual(z['tier'],'tape_only')
        self.assertIsNone(z['delivery_vwap_strict'])

    def test_conflicting_or_duplicate_day(self):
        with self.assertRaises(ValueError):
            d.terminal([toy()]*10)
        with self.assertRaises(ValueError):
            d.session('2025-02-01',None,(1000,1,120,120))
        bar = dict(h=150,l=100,c=120,v=1,p=0,s=127)
        with self.assertRaises(ValueError):
            d.session('2025-02-01',bar,(700,1,120,110))
        with self.assertRaises(ValueError):
            d.session('2025-02-01',bar,(700,1,120,120),[dict(vol=1,amount=121,close=120)])

    def test_long_and_receipt(self):
        self.assertEqual(d.cash(100,120,-30,3),7)
        self.assertIsNone(d.cash(100,120,None))
        self.assertIsNone(d.cash(None,120))

    def test_certified_coverage(self):
        proof = d.read(d.PUBLIC)
        self.assertEqual(d.verify(proof)['original_748']['old'],11)
        corrupt = copy.deepcopy(proof)
        corrupt['coverage']['linked_scored_607']['official'] = 1
        with self.assertRaises(ValueError):
            d.verify(corrupt)
