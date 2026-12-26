"""Portable coverage and accounting checks. Do not access either real family."""

from fractions import Fraction as F
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import scripts.lc_evidence as evidence
from scripts.lc_evidence import delivery_components as components


def support_rows(date, after):
    width = 8 if date == components.DELAYED else 1
    prior = dict(p_inv='30', p_earmarked='5', p_client='5', p_physical='40')
    following = {f'c_{key}': str(value) for key, value in zip(
        ('inv', 'earmarked', 'client', 'physical'), (*after, sum(after)), strict=True)}
    return [dict(date=date, layer=int(width == 8), root_pair=parent//width, parent=parent, branch=branch,
                 **prior, **following) for parent, branch in product(range(8*width), range(8))]


class DeliveryComponentsTest(unittest.TestCase):
    def test_equal_date_weight_does_not_eightfold_delay(self):
        dates = ['2026-02', '2026-03']
        available = dict(zip(dates, [support_rows(dates[0], (20,5,5)), support_rows(dates[1], (30,0,0))], strict=True))
        with patch.object(components, 'DATES', dates):
            result, coverage, branches = components.summarize((key, (available, {})) for key in components.SETTINGS)
        summary = result['full_22_equal_weight']
        self.assertEqual(summary['signed_net_decline_share_percent'], dict(saleable=50., earmarked=25., client=25.))
        self.assertEqual(summary['monthly_direction']['physical']['down'], 2)
        self.assertEqual(len(branches), 4*(64+512))
        self.assertEqual(len(coverage), 8)
        self.assertEqual(result['saleable_zero']['parent']['compressed'], 4*(8+64))

    def test_missing_setting_prevents_full_window_result(self):
        dates = ['2026-02', '2026-03']
        available = {'2026-02': support_rows('2026-02', (0,5,5))}
        with patch.object(components, 'DATES', dates):
            result, ledger, _ = components.summarize(
                (key, (available, {'2026-03': 512})) for key in components.SETTINGS)
        self.assertIsNone(result['full_22_equal_weight'])
        self.assertEqual(result['complete_common_dates'], 1)
        self.assertEqual(result['saleable_zero']['child']['at_boundary'], 4*64)
        self.assertEqual(sum(not row['accepted'] for row in ledger), 4)

    def test_signed_offset_and_physical_identity(self):
        row = support_rows('2026-02', (15,7,6))[0]
        changes, prior, child, error = components.branch_change(row)
        self.assertEqual(changes, dict(physical=F(-12), own=F(-13), saleable=F(-15), earmarked=F(2), client=F(1)))
        self.assertEqual((prior, child, error), (F(30), F(15), F(0)))
        report = components.main_summary({'2026-02': changes}, ['2026-02'])
        self.assertEqual(report['signed_net_decline_share_percent'], dict(saleable=125., earmarked=-16.666667,
                                                                          client=-8.333333))
        with self.assertRaisesRegex(ValueError, 'Physical stock identity'):
            components.branch_change(dict(row, c_physical='30'))

    def test_reject_partial_and_unmatched_replicas(self):
        with self.assertRaisesRegex(ValueError, 'sign families'):
            components.accepted_group(support_rows('2026-03', (18,5,5))[:-1], '2026-03')
        with self.assertRaisesRegex(ValueError, 'A/B'):
            components.replicas(({}, {'2026-03': 512}), ({}, {'2026-03': 448}))

    def test_closure_adapter_with_private_only_synthetic_receipts(self):
        rows = support_rows('2026-02', (20,5,5))+support_rows('2026-03', (30,0,0))

        def signed_note(_, version, ix, mode):
            self.assertIn(version, ('A', 'B'))
            return dict(ix=ix, mode=mode, dates=2, rows=len(rows), sha256_lf={},
                        local_sha256={'states.csv': 'synthetic'})

        def validate(receipt):
            self.assertEqual(receipt['id'], 495)
            self.assertEqual(len(receipt['cases']), len(components.SETTINGS))

        source = SimpleNamespace(FILES=[], read_version=signed_note, validate=validate,
                                 c=SimpleNamespace(OUT=SimpleNamespace(is_file=lambda: False)),
                                 path=lambda *_: Path('synthetic'))
        with patch.object(evidence, 'delivery_closure_verify', source, create=True), patch.object(
                components, 'rows', return_value=rows) as load:
            result, _, _ = components.summarize(components.closure(Path('.')))
        self.assertEqual(load.call_count, 4)
        self.assertEqual(result['complete_common_dates'], 2)
        self.assertIsNone(result['full_22_equal_weight'])


if __name__ == '__main__':
    unittest.main()
