"""Synthetic source and clock cases for #557."""

from math import log
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.lc_evidence import delivery_memory_inputs as memory


class ForbiddenFields(dict):
    def __getitem__(self, key):
        if key in ('reported', 'actual', 'mysteel', 'q', 'cpi'):
            raise AssertionError('An outcome field reached the fit')
        return super().__getitem__(key)


def example():
    target, prior = '2026-03', '2026-02'
    stamp = '2026-03-05 14:00'
    issues = {
        target: ForbiddenFields(target=target, forecast=stamp, prior='100', planned='120',
                                direct='1', plan_source='licensed-prior-issue'),
        prior: ForbiddenFields(target=prior, release=stamp, report_source='licensed-prior-issue'),
    }
    quotes = {prior: ForbiddenFields(day='2026-02-14', close1='1000', spot='1100',
                                    vol1='10', interest1='110', code1='LC2603')}
    return target, issues, quotes


class MemoryInputsTests(unittest.TestCase):
    def test_input_depends_only_on_plan_and_prior_target_expiry(self):
        target, issues, quotes = example()
        quotes[target] = object()
        with patch.object(memory, 'DATES', (target,)), patch.object(memory, 'source_tables',
                                                                   return_value=(issues, quotes)):
            self.assertEqual(memory.inputs(Path('fake'), 'A'), {target: [log(1.2), log(1000 / 1100)]})

    def test_never_move_the_previous_observation_to_the_older_opening(self):
        target, issues, quotes = example()
        quotes['2026-01'] = dict(quotes['2026-02'], close1='11000')
        self.assertEqual(memory.moments(target, issues, quotes), [log(1.2), log(1000 / 1100)])

    def test_same_day_or_later_prior_quote_is_refused(self):
        target, issues, quotes = example()
        for stamp in ('2026-02-14', '2026-02-13'):
            issues[target]['forecast'] = issues['2026-02']['release'] = stamp
            with self.assertRaisesRegex(ValueError, 'strictly precedes'):
                memory.moments(target, issues, quotes)

    def test_other_contract_and_other_plan_source_are_refused(self):
        target, issues, quotes = example()
        quote = quotes['2026-02']
        quote['code1'] = 'LC2604'
        with self.assertRaisesRegex(ValueError, 'LC expiry'):
            memory.moments(target, issues, quotes)
        quote['code1'] = 'LC2603'
        issues[target]['plan_source'] = 'another-release'
        with self.assertRaisesRegex(ValueError, 'share a signed release'):
            memory.moments(target, issues, quotes)

    def test_nonpositive_or_nonfinite_signed_prices_do_not_fall_back(self):
        target, issues, quotes = example()
        for value in ('0', 'inf', 'nan'):
            quotes['2026-02']['close1'] = value
            with self.assertRaisesRegex(ValueError, 'Positive finite'):
                memory.moments(target, issues, quotes)

    def test_bad_edition_fails_before_reading_private_sources(self):
        with patch.object(memory, 'signed') as signed:
            with self.assertRaisesRegex(ValueError, 'Original editions'):
                memory.inputs(Path('fake'), 'C')
            signed.assert_not_called()


if __name__ == '__main__':
    unittest.main()
