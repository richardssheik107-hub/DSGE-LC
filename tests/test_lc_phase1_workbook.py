"""Portable workbook arithmetic tests. These cannot certify a run of Excel."""
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / 'scripts/lc_phase1'
spec = importlib.util.spec_from_file_location('phase1_book', LIB / 'verify_book.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class PhaseOneWorkbookTests(unittest.TestCase):
    def row(self):
        return dict(mean_fx='7', sc6_usd='1000', quote_days='19', sc_cost='10',
                    basket='60000', n_dekads='3')

    def test_joint_shock_includes_price_currency_cross_term(self):
        x = audit.scenario(self.row())
        ore = (1100 * 7.1 - 1000 * 7.) * (154598 / 20000)
        delta3 = ore + 2.68 * 10 + .48 * 20
        self.assertAlmostEqual(x['new3'], 60000 + delta3)
        self.assertAlmostEqual(x['delta_all'], delta3 + 2.35 * 30 + 29 + 141.45)

    def test_incomplete_month_still_has_increments(self):
        x = self.row()
        with self.assertRaises(ValueError):
            audit.scenario(dict(x, n_dekads='2'))
        missing = audit.scenario(dict(x, basket='', n_dekads='2'))
        self.assertIsNone(missing['base'])
        self.assertIsNone(missing['new3'])
        self.assertEqual(missing['delta_all'], audit.scenario(x)['delta_all'])
        with self.assertRaises(ValueError):
            audit.difference(None, 0, 'Blank incorrectly converted to zero')
        with self.assertRaises(ValueError):
            audit.difference('nan', 'nan', 'Unrecognized missing value')

    def test_local_record_has_matching_code(self):
        path = ROOT / 'docs/validation/lc_phase1_workbook_20261216.json'
        record = json.loads(path.read_text(encoding='utf8'))
        self.assertFalse(record['includes_private_output_files'])
        self.assertEqual(record['historical_local_check']['tabs'], len(audit.TABS))
        local = record['historical_local_check']
        self.assertEqual(local['native_excel']['formulas_recalculated'], local['formula_count'])
        self.assertEqual(local['native_excel']['months_exercised'], 35)
        self.assertLess(local['native_excel']['max_abs_scenario_error'], 1.e-7)
        self.assertEqual(local['inputs']['result_files'], 178)
        self.assertEqual(record['print_review']['pages'], 15)
        files = {p.relative_to(ROOT).as_posix() for p in LIB.glob('book_*.py')}
        files.update(['scripts/lc_phase1/review_book.ps1', 'scripts/lc_phase1/verify_book.py'])
        self.assertEqual(files, set(record['sha256_lf']))
        for rel, digest in record['sha256_lf'].items():
            content = (ROOT / rel).read_bytes().replace(b'\r\n', b'\n')
            self.assertEqual(hashlib.sha256(content).hexdigest(), digest, rel)
