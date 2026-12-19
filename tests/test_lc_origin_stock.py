"""Check spending, stocks and rejection labels on the conditional grid."""
import unittest
from copy import deepcopy

from scripts.lc_evidence import origin_stock_report as report, pre_capacity
from scripts.lc_evidence.record import read


class OriginTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec = report.validate(read(report.OUT))
        cls.items = cls.rec['cases']

    def test_counts(self):
        self.assertEqual(len(self.items),16)
        self.assertTrue(all(q['conditional'] for q in self.items))
        levels = [x for q in self.items for x in q['levels']]
        self.assertEqual(sum(x['n'] for x in levels),16*4369)
        self.assertEqual(sum(x['active'] for x in levels),8)
        self.assertTrue(all(x['active']==0 for x in levels if x['depth']>0))

    def test_carry(self):
        for v in self.items:
            self.assertEqual(v['opening'],0.)
            self.assertAlmostEqual(v['D'],v['lag_commitment']+v['flexible'])
            self.assertAlmostEqual(v['Q'],v['D']+v['stock'])
            self.assertAlmostEqual(v['P']+.02+.05*v['stock']-.99*v['F']/v['rate'],v['E24'],places=8)
            self.assertAlmostEqual(v['P1']-v['F'],v['premium'])
            self.assertAlmostEqual(v['F']-v['P'],v['basis'])

    def test_distinct_restrictions(self):
        pre_capacity.validate(read(pre_capacity.OUT))
        self.assertEqual(sum(x['history_conflict'] for x in self.items),9)
        high = [v for v in self.items if v['stock'] and not v['history_conflict']]
        self.assertEqual([v['index'] for v in high],[4,5,6])
        for v in high:
            self.assertGreater(v['Q_ratio'],self.rec['market']['full']['high'])
            self.assertAlmostEqual(v['q_prev']*v['stock']/v['end']/v['Q'],v['Q_ratio'])
        self.assertLess(self.items[4]['stock'],.000002)
        self.assertGreater(self.items[5]['stock'],.002)

    def test_wrong_lag_is_not_funded(self):
        a = deepcopy(self.rec)
        a['cases'][5]['opening'] = a['cases'][5]['stock']
        with self.assertRaises(ValueError):
            report.validate(a)
        b = deepcopy(self.rec)
        b['cases'][12]['history_conflict'] = False
        with self.assertRaises(ValueError):
            report.validate(b)


if __name__=='__main__':
    unittest.main()
