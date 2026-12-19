import unittest

from scripts.lc_evidence import lot_terms as s


class TestLotTerms(unittest.TestCase):
    def test_amount_scenarios(self):
        price = dict(minimum=80, mean=90, maximum=120)
        cases = s.exposure_limits(10000, price, s.PLAN['stress'])
        self.assertEqual(len(cases), 6)
        self.assertAlmostEqual(max(x['upper'] for x in cases), 10050*1.13/(.9*80))
        self.assertAlmostEqual(min(x['lower'] for x in cases), 9950/(1.13*.93*120))
        for x in cases:
            self.assertTrue(x['lower'] < x['center'] < x['upper'])
        with self.assertRaises(ValueError):
            s.exposure_limits(0, price, s.PLAN['stress'])

    def test_events(self):
        rows = s.events()
        self.assertTrue(all(x['production_input_t'] is None for x in rows))
        self.assertEqual([x['specified_t'] for x in rows if x['kind'] == 'order'], [1500, 30])
        self.assertEqual([x['reported_supply_t'] for x in rows if x['product'] == 'LC'
                          and x['key'] == 'TL' and x['reported_supply_t'] is not None], [10])
        self.assertEqual([x['reported_supply_t'] for x in rows if x['product'] == 'LiOH'], [5])

    def test_public(self):
        record = s.read(s.OUT)
        m = s.validate(record)
        self.assertAlmostEqual(m['wukuang']['penalty_yuan'], 50000000+9032174.70)
        self.assertAlmostEqual(m['wukuang']['remaining_requested_principal'], 118259008.93+1969710.80)
        self.assertAlmostEqual(m['fangyuan']['q1_generous_upper_t'], 1233.59+56+5359.88-4344.13)
        self.assertEqual(m['tianli']['prepay_difference_yuan'], 100)
        self.assertAlmostEqual(m['tianli']['dec_stress_high_t'], 28.56)
        self.assertEqual(len(record['local_sha256']), 6)
        self.assertEqual(m['procurement'][2]['pct'], 100.)
        self.assertIsNone(m['procurement'][3]['pct'])

    def test_no_imputation(self):
        record = s.read(s.OUT)
        record['summary']['wukuang']['september_receipt_t'] = 0
        with self.assertRaises(ValueError):
            s.validate(record)
        record = s.read(s.OUT)
        record['summary']['procurement'][3]['pct'] = 87.02
        with self.assertRaises(ValueError):
            s.validate(record)
