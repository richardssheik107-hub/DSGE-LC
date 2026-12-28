import unittest
from datetime import date
from math import log
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_intent_clock as intent


PREV, TARGET = '2025-04', '2025-05'
ISSUE = 'https://xny.mysteel.com/a/25060518/fixture.html'


def fixture(forecast='2025-04-29', early='2025-05-02', opening='2025-04-20', expanded=False):
    prior, current = dict(reported='1000', actual_half='5', release=forecast, report_source='first'), dict(
        target=TARGET, direct='1', forecast=forecast, release='2025-06-05', plan_source='first',
        report_source=ISSUE, prior='1000', prior_half='5', planned='1200', plan_half='5',
        reported='1150', actual_half='5', flags='expanded|flag' if expanded else '')
    stocks = {m: dict(day=m+'-15', rank='10', stock_url='stocks', stock_sha256='fixture', mysteel='300')
              for m in (PREV, TARGET)}
    parse = date.fromisoformat
    clocks = {TARGET: dict(
        d0=parse(stocks[PREV]['day']), score=parse(stocks[TARGET]['day']), eve=parse('2025-04-25'),
        printed=dict(target_announcement=parse(forecast), realized_steel=parse('2025-06-05')),
        safe=dict(target_announcement=parse(early) if early else None,
                  opening_stock=parse(opening) if opening else None, opening_plan=parse('2025-04-22')))}
    return {PREV: prior, TARGET: current}, stocks, clocks


class IntentClockTests(unittest.TestCase):
    def test_same_issue_denominator_and_natural_month_before_scoring(self):
        report = intent._assemble(*fixture(), {}, (TARGET,))
        self.assertAlmostEqual(report['plan'][0], log(1.2))
        self.assertAlmostEqual(report['steel'][0], log(1.15))
        self.assertTrue(report['prior'][0] and report['early'][0] and report['joint'][0])
        self.assertTrue(all(a.shape == (1,) for a in report.values()))
        self.assertTrue(all(report[k].dtype.kind == 'b' for k in ('prior', 'early', 'joint', 'expanded')))

    def test_monthly_label_conservative_single_and_joint_are_separate(self):
        actual = intent._assemble(*fixture(forecast='2025-05-02', early='2025-05-04', opening=None), {}, (TARGET,))
        self.assertFalse(actual['prior'][0])
        self.assertTrue(actual['early'][0])
        self.assertFalse(actual['joint'][0])
        for early in (None, '2025-05-15', '2025-05-16'):
            with self.subTest(early=early):
                report = intent._assemble(*fixture(early=early), {}, (TARGET,))
                self.assertTrue(report['prior'][0])
                self.assertFalse(report['early'][0] or report['joint'][0])

    def test_expansion_requires_both_signed_flag_and_original_issue(self):
        report = intent._assemble(*fixture(expanded=True), {TARGET: ISSUE}, (TARGET,))
        self.assertTrue(report['expanded'][0])
        with self.assertRaisesRegex(ValueError, 'expansion flags'):
            intent._assemble(*fixture(expanded=True), {}, (TARGET,))
        with self.assertRaisesRegex(ValueError, 'observed production issue'):
            intent._assemble(*fixture(expanded=True), {TARGET: ISSUE.replace('fixture', 'different')}, (TARGET,))

    def test_rejects_rewound_denominator_and_month_end_label_substitution(self):
        plans, stocks, clocks = fixture()
        plans[TARGET]['prior'] = '900'
        with self.assertRaisesRegex(ValueError, 'same printed production issue'):
            intent._assemble(plans, stocks, clocks, {}, (TARGET,))
        plans, stocks, clocks = fixture()
        clocks[TARGET]['score'] = date(2025, 5, 31)
        with self.assertRaisesRegex(ValueError, 'strict trading-day clock'):
            intent._assemble(plans, stocks, clocks, {}, (TARGET,))

    def test_public_loader_rejects_conflicting_editions(self):
        with (patch.object(intent.timing, 'snapshot'),
              patch.object(intent.timing, 'aggregate', return_value=intent.read(intent.CLOCK)['timing']),
              patch.object(intent, '_expansion_sources', return_value={}),
              patch.object(intent.rounding.signed, 'sources', side_effect=[({}, {}), ({'x': {}}, {})])):
            with self.assertRaisesRegex(ValueError, 'Both original volume and market editions'):
                intent.observed(Path('unused/delivery'))


if __name__ == '__main__':
    unittest.main()
