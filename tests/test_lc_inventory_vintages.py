"""Portable checks only. Replaying the private samples requires the study folder."""
import math
import re
import unittest
from datetime import date
from decimal import Decimal as D
from urllib.parse import urlsplit

from scripts.lc_evidence import inventory_vintages as audit


class InventoryAudit(unittest.TestCase):
    def test_physical_stock_and_coverage_can_diverge(self):
        self.assertEqual(audit.coverage(100, 110, 100, 120), -1)
        self.assertEqual(audit.coverage(100, 100, 120, 100), 1)
        self.assertEqual(audit.coverage(100, 110, 100, 110), 0)
        with self.assertRaises(ValueError):
            audit.coverage(1, 0, 1, 0)

    def test_calendar_days_reverse_a_monthly_ratio(self):
        self.assertEqual(audit.coverage(100, 101, 100, 100), 1)
        self.assertEqual(audit.coverage(100, 101, 100, 100, 31, 28), -1)
        self.assertEqual(audit.days('2024-02'), 29)
        self.assertEqual(audit.shift('2025-01'), '2024-12')

    def test_prior_window_does_not_use_current_production_or_fill(self):
        q = {'2023-12': 31, '2024-01': 62, '2024-02': 87, '2024-03': 310}
        self.assertEqual(audit.rolling(q, '2024-03', 1), (180, 91))
        self.assertEqual(audit.rolling(q, '2024-03', 0), (459, 91))
        self.assertIsNone(audit.rolling(q, '2024-02', 1))

    def test_flat_and_reverse(self):
        self.assertEqual(audit.paired([0, -1, 1], [1, 1, 1]),
                         dict(same=1, flat=1, opposite=1, both_up=1))
        with self.assertRaises(ValueError):
            audit.paired([1], [])

    def test_benchmark_levels_not_percentage_points(self):
        rates = {'2024-10': D(1), '2024-11': D(2), '2024-12': D(8)}
        x = audit.benchmark(rates, rates, ['2024-11', '2024-12'])
        self.assertEqual(x['wins'], 2)
        self.assertAlmostEqual(x['mae_flat'], math.log(8)/2, places=6)
        self.assertEqual(x['mae_scale'], 0)
        self.assertEqual(x['leave_one_out_wins'], 2)

    def test_published_index_and_aggregate(self):
        sources = audit.rows(audit.CAT/'sources.csv')
        self.assertEqual(len(sources), len({r['id'] for r in sources}))
        self.assertEqual(len(sources), len({r['sha256'] for r in sources}))
        for r in sources:
            self.assertRegex(r['sha256'], r'^[a-f0-9]{64}$')
            self.assertLessEqual(date.fromisoformat(r['published']), date.fromisoformat(r['retrieved']))
            self.assertEqual(urlsplit(r['url']).scheme, 'https')
            self.assertFalse(urlsplit(r['url']).query)
        s = audit.read(audit.CAT/'summary.json')
        for path, signature in s['sha256_lf'].items():
            self.assertEqual(audit.digest(audit.ROOT/path, lf=True), signature)
        self.assertFalse(re.search(r'(?:[A-Za-z]:\\|monthly_flags|old_t|original_panel_t)', str(s)))
        for series in s['agreement'].values():
            for metric in ('daily', 'tonnes', 'ratio'):
                self.assertEqual(sum(series[metric][k] for k in ('same', 'opposite', 'flat')), series['n'])
        self.assertEqual(s['monthly']['tonnes']['all'], dict(up=11, down=10, flat=1))
        self.assertEqual(s['monthly']['daily']['when_tonnes_up']['down'], 4)
        self.assertEqual(s['monthly']['trailing3']['when_tonnes_up']['down'], 1)
        self.assertEqual(s['weekly_comparison']['all']['n'], 14)
        self.assertEqual(s['scale_benchmark']['core']['daily']['wins'], 7)
        self.assertEqual(s['weekly_bridge']['triple_weeks'], 4)
        bridge = s['weekly_bridge']['week_change_pct']
        self.assertTrue(all(bridge[x] < 0 for x in ('old', 'may', 'ownership')))
        self.assertGreater(bridge['incorrect_splice'], 100)


if __name__ == '__main__':
    unittest.main()
