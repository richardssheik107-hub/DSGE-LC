import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_forward_bulletin as forward


def fixture(target='2024-02', forecast='2024-01-29', next_forecast='2024-03-03', safe='2024-02-02'):
    prev, nxt = (forward.calendar.shift(target, k) for k in (-1, 1))
    previous = dict(target=prev, report_source='current', release=forecast, reported='1000', actual_half='5')
    current = dict(target=target, direct='1', forecast=forecast, plan_source='current',
                   report_source='next', release=next_forecast, prior='1000', prior_half='5',
                   planned='1100', plan_half='5', reported='1080', actual_half='10',
                   flags='expanded' if target in forward.calendar.EXPAND else '')
    upcoming = dict(target=nxt, direct='1', forecast=next_forecast, plan_source='next',
                    prior='1080', prior_half='10', planned='1200', plan_half='10',
                    flags='expanded' if nxt in forward.calendar.EXPAND else '')
    clock = dict(printed=dict(target_announcement=date.fromisoformat(forecast),
                              realized_steel=date.fromisoformat(next_forecast)),
                 safe=dict(target_announcement=date.fromisoformat(safe) if safe else None))
    return {prev: previous, target: current, nxt: upcoming}, {target: clock}, (target,)


class ForwardBulletinTests(unittest.TestCase):
    def test_tonnes_and_natural_months_share_two_consecutive_bulletins(self):
        result = forward._assemble(*fixture())
        self.assertEqual(tuple(result), forward.FIELDS)
        self.assertTrue(all(x.shape == (1,) for x in result.values()))
        self.assertEqual([result[k][0] for k in forward.FIELDS[:6]], [1000, 1080, 1100, 1200, 29, 31])
        self.assertTrue(all(result[k].dtype.kind == 'b' and result[k][0] for k in ('early', 'safe', 'regular')))

    def test_early_and_safe_use_different_dates_and_strict_cutoff(self):
        result = forward._assemble(*fixture(forecast='2024-02-02', safe='2024-02-03'))
        self.assertFalse(result['early'][0])
        self.assertTrue(result['safe'][0])
        for late in (None, '2024-03-03', '2024-03-04'):
            with self.subTest(late=late):
                result = forward._assemble(*fixture(safe=late))
                self.assertTrue(result['early'][0])
                self.assertFalse(result['safe'][0])

    def test_either_endpoint_expansion_flags_the_pair(self):
        for t, seen, nxt in (('2025-01', '2024-12-29', '2025-02-03'),
                             ('2025-02', '2025-01-29', '2025-03-03')):
            with self.subTest(t=t):
                result = forward._assemble(*fixture(t, seen, nxt, None))
                self.assertFalse(result['regular'][0])

    def test_rejects_mismatched_bulletin_precision_source_or_clock(self):
        for month, field, value in (('2024-02', 'prior_half', '2'), ('2024-03', 'prior_half', '5'),
                                    ('2024-02', 'reported', '1070'), ('2024-03', 'plan_source', 'other')):
            with self.subTest(month=month, field=field):
                issues, clock, days = fixture()
                issues[month][field] = value
                with self.assertRaisesRegex(ValueError, 'same source, tonnes and display precision'):
                    forward._assemble(issues, clock, days)
        issues, clock, days = fixture()
        clock[days[0]]['printed']['realized_steel'] = date(2024, 3, 4)
        with self.assertRaisesRegex(ValueError, 'Strictly ordered'):
            forward._assemble(issues, clock, days)

    def test_load_binds_one_signed_edition_and_original_22_months(self):
        study = Path('..').resolve()
        days = forward.timing.memory.DATES
        with (patch.object(forward.rounding.signed, 'sources', return_value=({}, {})) as source,
              patch.object(forward.timing, 'series', return_value={}) as clock,
              patch.object(forward, '_assemble', return_value={'q': np.ones(22)}) as assemble):
            self.assertEqual(forward.load(study, 'B', days)['q'].shape, (22,))
            source.assert_called_once_with(study, 'B')
            clock.assert_called_once_with(study, 'B')
            assemble.assert_called_once_with({}, {}, days)
            with self.assertRaisesRegex(ValueError, '22-target calendar'):
                forward.load(study, 'B', days[::-1])


if __name__ == '__main__':
    unittest.main()
