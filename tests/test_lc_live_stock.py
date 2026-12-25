"""Portable tests. Full private reconstructions run via live_stock and live_stock_check."""
import copy
from math import log
import unittest

import numpy as np

from scripts.lc_evidence import live_stock as main
from scripts.lc_evidence import live_stock_check as independent
from scripts.lc_evidence.record import read


class Visibility(unittest.TestCase):
    def test_adjacent_pair_and_same_day(self):
        pages = {'2025-10': {'published': '2025-11-04 09:10'},
                 '2025-11': {'published': '2025-12-03 12:00'},
                 '2025-12': {'published': '2026-02-07 09:01'},
                 '2026-01': {'published': '2026-02-06 14:00'}}
        self.assertEqual(main.cutoff(pages, '2026-02-07')[0], '2025-11')
        self.assertEqual(main.cutoff(pages, '2026-02-08'), ('2026-01', '2026-02-07 09:01'))
        with self.assertRaises(ValueError):
            main.cutoff(pages, '2025-12-03')

    def test_calendar_omission(self):
        records = [dict(month='2025-05', opening='2025-03', from_print='2025-03', to_print='2025-04'),
                   dict(month='2025-06', opening='2025-04', from_print='2025-04', to_print='2025-05'),
                   dict(month='2025-07', opening='2025-05', from_print='2025-05', to_print='2025-06')]
        cases = {(kind, date): kept for kind, date, kept in main.leave(records, 'time')}
        self.assertEqual(cases['month', '2025-04'], [])
        self.assertEqual(cases['link', '2025-06'], [records[0], records[2]])
        other = {(kind, date): kept for kind, date, kept in main.leave(records, 'layer')}
        self.assertEqual(other['month', '2025-04'], records[1:])

    def test_logarithmic_mean_at_equal_totals(self):
        old = dict(stock_t=9, downstream_t=2, smelter_t=4, other_t=3, total_minus_three=0)
        now = dict(old, downstream_t=3, smelter_t=2, total_minus_three=1)
        values = main.compose_total(now, old)
        self.assertEqual(values['total'], 0)
        self.assertAlmostEqual(values['downstream'], 1/9)
        self.assertAlmostEqual(values['discrepancy'], 1/9)
        self.assertAlmostEqual(values['smelter'], -2/9)
        self.assertAlmostEqual(main.compose_total(dict(now, stock_t=8, total_minus_three=0), old)['total'],
                               log(8/9))
        with self.assertRaises(ValueError):
            main.compose_total(dict(now, total_minus_three=0), old)

    def test_control_and_projection(self):
        a, b, z = [np.array(x, float) for x in
                   [[0, 4, -4, 1, -1], [2, 1, -5, -1, 3], [3, 0, -2, 1, -2]]]
        r = main.extra(a, b, z, 'z')
        self.assertAlmostEqual(r['conditional_z'], independent.hold(a, b, z))
        self.assertAlmostEqual(r['projection_z']+r['remainder_z'], main.corr(a, b))
        with self.assertRaises(ValueError):
            main.project(a, np.ones((5, 2)))
        with self.assertRaises(ValueError):
            main.design([dict(SMM=1, SMM_close=1)]*4, 'SMM', 'close', 'expost')

    def test_interval_shared_levels(self):
        dates = main.MONTHS[:main.PRIOR]
        labels = {m: {'stock_t': 10, 'smelter_t': 4} for m in dates[:17]}
        other = {m: dict(smelter_lo=4, smelter_hi=5, downstream_lo=2, downstream_hi=4,
                         other_lo=3, other_hi=4) for m in dates[17:]}
        table = [dict(month=m, mysteel=3, a=log(3), last=labels.get(m)) for m in dates]
        weights = np.ones(21)
        got = main.envelopes(labels, other, table, weights)
        self.assertAlmostEqual(got['S_lo'], 0.)
        self.assertAlmostEqual(got['S_hi'], log(5/4))
        self.assertAlmostEqual(got['share_lo'], log((4/12) / (4/10)))
        self.assertAlmostEqual(got['share_hi'], log((5/10) / (4/10)))
        alternate = independent.chart_vertices(table, other, weights)
        for key, val in got.items():
            self.assertAlmostEqual(val, alternate[key])

    def test_certificates(self):
        primary = read(main.OUT)
        audit = read(independent.OUT)
        self.assertTrue(main.verify(primary))
        self.assertTrue(independent.verify(audit))
        self.assertEqual(audit['numeric_fields'], 23234)
        for source in main.P['sources']:
            for quote in main.P['quotes']:
                prefix = f'{source}.{quote}'
                b = primary['primary'][f'book.{prefix}.expost']
                self.assertAlmostEqual(b['corr_b_share'], audit['rank10']['last.'+prefix]['share'])
        self.assertEqual(audit['calendar']['before']['rank10']['previous'], 0)
        self.assertEqual(primary['timing']['raw_end_traces'], 0)
        self.assertEqual(primary['timing']['prior']['own_month_after_quote'], 22)
        self.assertEqual(primary['timing']['seen']['own_month_after_quote'], 4)
        changed = copy.deepcopy(primary)
        changed['primary']['prior.SMM.close.expost']['c_V'] += .01
        with self.assertRaises(ValueError):
            main.verify(changed)

    def test_short_panel_and_signed_counterexamples(self):
        data = read(main.OUT)
        audit = read(independent.OUT)
        self.assertFalse(any(k.startswith('seen.') and not k.endswith('raw') for k in data['primary']))
        for quote in main.P['quotes']:
            counts = audit['stress'][f'last.SMM.{quote}.cross']['share']
            self.assertLess(counts['negative'], 238)
            self.assertGreater(counts['high'], 0.)
            self.assertEqual(audit['stress'][f'last.SMM.{quote}.all']['share']['negative'], 14)
        self.assertGreater(audit['rank10']['first.SMM.close']['share'], 0.)


if __name__ == '__main__':
    unittest.main()
