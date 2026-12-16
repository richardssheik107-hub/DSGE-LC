"""Portable checks for the firm cost supplement. No source PDFs required."""
import importlib.util
from decimal import Decimal
from pathlib import Path
import unittest
from unittest.mock import patch

LIB = Path(__file__).resolve().parents[1] / 'scripts/lc_phase1/firm_cost_extra.py'
spec = importlib.util.spec_from_file_location('firm_cost_extra', LIB)
cost = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cost)


class FirmCostExtraTests(unittest.TestCase):
    def test_public_coverage(self):
        files = cost.read_sources()
        audit = cost.verify(files)
        self.assertEqual([len(files), audit['pages_listed'], audit['monthly_data_added']], [34, 74, 0])
        self.assertEqual(sum(d['rows'] for d in audit['local_tables'].values()), 95)
        self.assertIn('分母未明', files['GF25']['period'])
        self.assertEqual(audit['local_tables']['藏格生产成本.csv']['rows'], 1)
        self.assertEqual(audit['local_tables']['九岭采购与消耗.csv']['rows'], 20)

    def test_cells_keep_boundaries_and_dashes(self):
        self.assertEqual(cost.numbers('示例  1,234.56    12.00   -    0'),
                         [Decimal('1234.56'), 12, None, 0])
        with self.assertRaises(ValueError):
            cost.line('碳酸锶  1,122.30', '碳酸锂')
        with self.assertRaises(ValueError):
            cost.line('蒸汽 1\n蒸汽 2', '蒸汽')

    def test_quarterly_reset_and_end(self):
        ytd = {'ZG' + str(y) + s: (i*3, i*2)
               for y in range(22, 26) for i, s in enumerate(['Q1','H1','Q3',''], 1)}
        rows = cost.quarters(ytd)
        self.assertEqual([len(rows), rows[0]['季度'], rows[-1]['季度']], [15, '2022Q1', '2025Q3'])
        self.assertTrue(all((r['产量吨'], r['销量吨']) == (3,2) for r in rows))
        ytd['ZG24Q3'] = (1, 6)
        with self.assertRaises(ValueError):
            cost.quarters(ytd)

    def test_source_mismatch_stops_before_extraction(self):
        files = cost.read_sources()
        with patch.object(Path, 'read_bytes', return_value=b'unrelated'), \
             patch.object(cost.subprocess, 'check_output') as run:
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                cost.read_pages(Path('.'), files)
            run.assert_not_called()
