"""Synthetic #483-style archives and clock cases for #561."""

from math import log
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.lc_evidence import delivery_late_inputs as late


def fixture():
    clock = {}

    def row(month, label, printed, safe, **fields):
        clock[label] = dict(period=month, shown=printed, screened='1', safe_day=safe)
        return {'统计月': month, '来源': label, '发布时点': printed, **fields}

    m, p, d = '2026-05', '2026-06', '2026-07'
    actual = {
        m: row(m, 'p1', '2026-06-05', '2026-06-05',
               **{late.OUTPUT: 100, late.ANNOUNCED: 120, '下月': p}),
        p: row(p, 'p2', '2026-07-01', '2026-07-02',
               **{late.OUTPUT: 115, late.ANNOUNCED: 125, '下月': d}),
        d: row(d, 'p3', '2026-08-04', '2026-08-05', **{late.OUTPUT: 130}),
    }
    stock = {
        m: row(m, 's1', '2026-06-10', '2026-06-15', **{late.INVENTORY: 10}),
        p: row(p, 's2', '2026-07-07', '2026-07-07', **{late.INVENTORY: 8}),
        d: row(d, 's3', '2026-08-06', '2026-08-06', **{late.INVENTORY: 9}),
    }
    vintage = dict(date=d, month=m, root=p, layer=0, opening=0.1, published='2026-06-10',
                   volume_release='2026-06-05', deadline='2026-07-01', source='s1', plan_source='p1',
                   safe=['2026-06-15', '2026-06-05', '2026-07-02'])
    return d, vintage, actual, stock, clock


class LateInputsTests(unittest.TestCase):
    def test_fit_uses_both_announcements_without_target_or_prior_stock_outcomes(self):
        d, vintage, actual, stock, clock = fixture()
        actual[d] = stock[d] = stock['2026-06'] = object()
        with patch.object(late, 'DATES', (d,)), patch.object(
            late, 'fit_sources', return_value=({d: vintage}, actual, stock, clock)
        ):
            self.assertEqual(late.inputs(Path('not-accessed'), 'A'), {d: {
                'month': '2026-05', 'first': '2026-06', 'cover': 0.1,
                'ratio': 1.2, 'revision': 125 / 115,
            }})

    def test_clock_uses_conservative_target_bulletin_and_later_outcomes(self):
        d, vintage, actual, stock, clock = fixture()
        record = late.input_row(d, vintage, actual, stock, clock)
        z = late.clock_row(d, record, actual, stock, clock)
        self.assertEqual(z['inputs_safe'], '2026-07-02')
        self.assertFalse(z['before_target_month'])
        self.assertFalse(z['opening_available_at_first_plan'])
        self.assertFalse(z['prior_outcome_inventory_available_at_input'])
        clock['p2']['safe_day'] = '2026-08-04'
        with self.assertRaisesRegex(ValueError, 'outcomes must be later'):
            late.clock_row(d, record, actual, stock, clock)

    def test_realized_log_outcomes_do_not_use_either_plan(self):
        d, _, actual, stock, clock = fixture()
        del actual['2026-06'][late.ANNOUNCED]
        self.assertEqual(late.outcome_row(d, actual, stock, clock), [log(130 / 115), log(9 / 8)])

    def test_wrong_issue_period_or_clock_is_refused(self):
        d, vintage, actual, stock, clock = fixture()
        actual['2026-06']['下月'] = '2026-08'
        with self.assertRaisesRegex(ValueError, 'target revision'):
            late.input_row(d, vintage, actual, stock, clock)
        actual['2026-06']['下月'] = d
        clock['s1']['safe_day'] = '2026-07-01'
        vintage['safe'][0] = '2026-07-01'
        with self.assertRaisesRegex(ValueError, 'predate'):
            late.input_row(d, vintage, actual, stock, clock)

    def test_wrong_opening_or_unscreened_source_fails_without_replacement(self):
        d, vintage, actual, stock, clock = fixture()
        stock['2026-05'][late.INVENTORY] *= 2
        with self.assertRaisesRegex(ValueError, 'physical opening'):
            late.input_row(d, vintage, actual, stock, clock)
        clock['s1']['screened'] = '0'
        with self.assertRaisesRegex(ValueError, 'screened publication'):
            late.input_row(d, vintage, actual, stock, clock)


if __name__ == '__main__':
    unittest.main()
