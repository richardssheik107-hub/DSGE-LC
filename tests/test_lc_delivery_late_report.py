"""Synthetic privacy and denominator tests for the public #563 receipt."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.lc_evidence import delivery_late_report as report


ROLES = ((1, 'free'), (1, 'near'), (3, 'free'), (3, 'near'))
STAMP = {'synthetic.py': 'synthetic_fingerprint'}
BASE = Path('unused-synthetic-base')
PUBLIC = report.ROOT/'docs/validation/lc_evidence_delivery_late_report_20261226.json'


def numerical(early=40, late=38):
    return dict(targets=5, attempts=40, early=early, late=late,
                initial_branches=early*18720, revised_branches=late*139776,
                max_raw=1.e-12 if early else None, max_scaled=1.e-13 if early else None,
                max_initial=1.e-13 if early else None)


def private():
    return dict(index='PRIVATE_MOCK_INDEX', audit=dict(
        dates={f'2030-0{k}': {'stock': 1000.*k, 'output': 2000.*k}
               for k in range(1, 6)}, aggregate={'output': 987654321.125}))


class LateReportTest(unittest.TestCase):
    def setUp(self):
        for p in (patch.object(report, 'fingerprints', return_value=STAMP),
                  patch.object(report, 'check_hashes', create=True)):
            p.start()
            self.addCleanup(p.stop)

    def discharge(self, make=None):
        payload = make if make is not None else lambda _i, _m, _edition: (numerical(), private())
        with patch.object(report, 'evaluate',
                          side_effect=lambda _base, i, m, edition: payload(i, m, edition)) as evaluator:
            out = report.release(BASE)
            self.assertEqual([a.args for a in evaluator.call_args_list],
                             [(BASE, i, m, v) for i, m in ROLES for v in 'AB'])
        return out

    def test_numerical_projection_leaves_all_five_dated_economic_rows_private(self):
        out = self.discharge()
        self.assertEqual(out, dict(id=563, sha256_lf=STAMP,
                                   groups={f'i{i}_{m}': numerical() for i, m in ROLES}))
        published = json.dumps(out, allow_nan=False)
        for private_item in ('2030-', 'stock', 'output', 'aggregate', 'PRIVATE_MOCK_INDEX', '987654321.125'):
            self.assertNotIn(private_item, published)

    def test_rejects_a_b_differences_in_private_data_even_if_numbers_agree(self):
        def differs(i, m, edition):
            receipt = private()
            if (i, m, edition) == (3, 'near', 'B'):
                receipt['audit']['dates']['2030-03']['stock'] += .01
            return numerical(), receipt
        with self.assertRaisesRegex(ValueError, 'Paired physical evidence'):
            self.discharge(differs)

    def test_rejects_a_b_differences_in_numerical_results_even_if_private_data_agree(self):
        def differs(i, m, edition):
            x = numerical(late=37) if (i, m, edition) == (1, 'free', 'B') else numerical()
            return x, private()
        with self.assertRaisesRegex(ValueError, 'Paired physical evidence'):
            self.discharge(differs)

    def test_consistent_wrong_branch_counts_are_not_released(self):
        for k in ('initial_branches', 'revised_branches'):
            with self.subTest(field=k):
                bad = numerical()
                bad[k] -= 16
                with self.assertRaises(ValueError):
                    self.discharge(lambda *_: (bad, private()))

    def test_consistent_economic_data_in_numerical_receipt_are_not_released(self):
        for key, value in (('dates', private()['audit']['dates']),
                           ('output_growth', .0125),
                           ('max_raw', {'stock': 72.})):
            with self.subTest(field=key):
                row = dict(numerical(), **{key: value})
                with self.assertRaises(ValueError):
                    self.discharge(lambda *_: (row, private()))

    def test_coverage_and_numeric_gates_not_economic_values(self):
        report.portable(self.discharge(lambda *_: (numerical(0, 0), private())))
        clean = self.discharge()
        for k, value in (('targets', 4), ('attempts', 39), ('early', True), ('late', 41),
                         ('max_raw', float('nan')), ('max_scaled', float('inf')),
                         ('max_initial', None), ('max_initial', 1.)):
            with self.subTest(field=k, bad=value):
                tampered = deepcopy(clean)
                tampered['groups']['i1_free'][k] = value
                with self.assertRaises(ValueError):
                    report.portable(tampered)


class PublishedLateReportTest(unittest.TestCase):
    def test_checked_in_public_version_passes_full_portable_validation(self):
        if not PUBLIC.is_file():
            self.skipTest('The public five-month numerical receipt has not been generated')
        result = report.read(PUBLIC)
        report.portable(result)


if __name__ == '__main__':
    unittest.main()
