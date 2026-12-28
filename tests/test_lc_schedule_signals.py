"""Portable invariants; no downloads, solver calls or licensed observations."""
import copy
import unittest

import numpy as np

from scripts.lc_evidence import schedule_signals as s


class ScheduleSignalsTest(unittest.TestCase):
    def test_year_boundary_and_calendar(self):
        self.assertEqual(s.following('2025-12'), '2026-01')
        self.assertEqual(s.day_adjust('2025-12'), 0)
        self.assertAlmostEqual(s.day_adjust('2024-01'), 100*np.log(31/29))
        self.assertAlmostEqual(s.day_adjust('2025-01')+s.day_adjust('2025-02'), 0)

    def test_centering_and_shared_calendar(self):
        y = np.array([-3., 3., 1., -1.])
        mask = np.arange(4) < 2
        self.assertAlmostEqual(s.breakdown(y, mask)['share'], .9)
        self.assertAlmostEqual(s.breakdown(y+7, mask)['sd'], 3.)
        x = np.array([1., -2., 4., -3., 7., 3.])
        z = np.array([2., 4., -1., 0., 2., 5.])
        days = np.array([8., -8., 3., -3., 0., 0.])
        self.assertAlmostEqual(s.partial_calendar(x, z, days), s.partial_calendar(x+days, z+days, days))
        self.assertIsNone(s.partial_calendar(x, z, np.zeros(6)))

    def test_no_tiny_correlations(self):
        self.assertEqual(s.assoc([], []), dict(n=0, same=0, zero=0))
        self.assertEqual(s.assoc([1, 2, 3], [1, -1, 0]), dict(n=3, same=1, zero=1))
        self.assertIsNone(s.assoc([1]*5, list(range(5)))['r'])
        with self.assertRaises(ValueError):
            s.assoc([1., np.nan], [1., 3.])

    def test_public_release(self):
        out = s.read(s.CAT/'summary.json')
        s.verify(out)
        stale = copy.deepcopy(out)
        stale['groups']['all']['model_outer_sd']['S'] += .1
        with self.assertRaises(ValueError):
            s.verify(stale)
        paired = out['paired_surveys']
        self.assertEqual(paired['earlier_and_pre_month']['monthly']['n'], 0)
        self.assertEqual(paired['lag']['monthly']['n'], 10)
        self.assertEqual(paired['ore']['comparable_pairs'], 7)
        self.assertEqual(paired['weekly']['verified'], 18)
        self.assertEqual(out['n_before_start'], 3)
        self.assertEqual(len(out['three_month_windows_by_first_month']), 12)

    def test_no_lookahead_in_ledger(self):
        sources = s.mapped(s.rows(s.CAT/'sources.csv'), 'id')
        cohort = s.months('2024-08', '2026-06')
        cohort.remove('2025-04')
        when = [sources['lc'+m.replace('-', '')]['published'][:10] for m in cohort]
        targets = [s.following(m)+'-01' for m in cohort]
        self.assertEqual(sum(x < t for x, t in zip(when, targets, strict=True)), 3)
        for m in s.months('2026-01', '2026-11'):
            dates = [sources[k+m.replace('-', '')]['published'][:10] for k in ('lfp', 'lc')]
            self.assertFalse(dates[0] < dates[1] < s.following(m)+'-01')


if __name__ == '__main__':
    unittest.main()
