"""Synthetic whole-window and leave-out checks for paired dispatch scores."""

import json
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_scores as dispatch
from scripts.lc_evidence.delivery_history_release import validate_counts
from scripts.lc_evidence.record import months


DATES = tuple(d for d in months('2024-08', '2026-06') if d != '2025-04')


def fixture(observation=(1., -2., 3., -4.), old=(-1., 4., -2., 3.), new=None):
    arrays = [observation, old, observation if new is None else new]
    panels = [{d: np.array(values) for d in DATES} for values in arrays]
    groups = {d: f'group_{j}' for j, d in enumerate(DATES)}
    return (*panels, groups)


class DispatchScoreTests(unittest.TestCase):
    def test_full_early_two_calendar_segments_and_announcement_groups(self):
        observed, reference, candidate, groups = fixture()
        groups[DATES[1]] = groups[DATES[0]]
        flags = {d: np.bool_(j < 6) for j, d in enumerate(DATES)}
        result = dispatch.score(DATES, observed, reference, candidate, flags, groups)
        validate_counts(result)
        full = result['full']
        self.assertEqual((full['targets'], full['paired']), (22, 22))
        self.assertEqual(full['direction_hits']['reference']['all'], 0)
        self.assertEqual(full['direction_hits']['candidate']['all'], 22)
        self.assertEqual(full['direction_advantage']['all'], 'positive')
        self.assertEqual(set(full['relative_gain'].values()), {'positive'})
        self.assertEqual(result['early']['direction_hits']['candidate']['all'], 6)
        self.assertEqual(result['leave_segment']['omit_1']['targets'], 14)
        self.assertEqual(result['leave_segment']['omit_2']['targets'], 8)
        leave = result['leave_announcement']
        self.assertEqual((leave['windows'], leave['scored']), (21, 21))
        self.assertEqual(leave['relative_gain']['joint']['positive'], 21)
        public = json.dumps(result, allow_nan=False)
        self.assertFalse(any(d in public for d in DATES))
        self.assertNotIn('group_0', public)

    def test_missing_rows_preserve_denominators_and_block_only_affected_windows(self):
        observed, reference, candidate, groups = fixture()
        del observed[DATES[0]]
        candidate[DATES[0]] = None
        del candidate[DATES[3]]
        groups[DATES[3]] = groups[DATES[0]]
        result = dispatch.score(DATES, observed, reference, candidate, set(DATES[:6]), groups)
        full = result['full']
        self.assertEqual((full['targets'], full['paired']), (22, 20))
        self.assertEqual(full['missing'], dict(any=2, observed=1, reference=0, candidate=2))
        self.assertIsNone(full['direction_hits'])
        self.assertIsNone(full['relative_gain'])
        self.assertIsNone(result['early']['relative_gain'])
        first, second = result['leave_segment'].values()
        self.assertEqual((first['targets'], first['paired'], first['relative_gain']['joint']), (14, 14, 'positive'))
        self.assertEqual((second['targets'], second['paired']), (8, 6))
        self.assertIsNone(second['relative_gain'])
        deletions = result['leave_announcement']
        self.assertEqual((deletions['windows'], deletions['scored'], deletions['incomplete']), (21, 1, 20))
        self.assertEqual(deletions['relative_gain']['joint']['positive'], 1)

    def test_equal_axis_relative_loss_differs_from_pooling_raw_errors(self):
        observed, reference, candidate, groups = fixture((1., 100., 1., 100.), (2., 100., 1., 100.),
                                                          (1., 105., 1., 100.))
        result = dispatch.score(DATES, observed, reference, candidate, (), groups)
        self.assertEqual(result['full']['relative_gain'],
                         dict(spot='positive', output='negative', stock='zero', premium='zero', joint='positive'))
        self.assertIsNone(result['early']['direction_hits'])

    def test_zero_observed_axis_and_thin_timing_window_are_suppressed(self):
        observed, reference, candidate, groups = fixture((1., -2., 3., 0.))
        result = dispatch.score(DATES, observed, reference, candidate, DATES[:5], groups)
        self.assertEqual(result['full']['direction_hits']['candidate']['all'], 22)
        self.assertIsNone(result['full']['relative_gain']['premium'])
        self.assertIsNone(result['full']['relative_gain']['joint'])
        self.assertEqual(result['early']['targets'], 5)
        self.assertIsNone(result['early']['relative_gain'])
        self.assertEqual(result['leave_announcement']['relative_gain']['joint']['uninformative'], 22)

    def test_rejects_unordered_calendar_missing_groups_and_invalid_numeric_rows(self):
        observed, reference, candidate, groups = fixture()
        with self.assertRaisesRegex(ValueError, 'chronological order'):
            dispatch.score(reversed(DATES), observed, reference, candidate, (), groups)
        with self.assertRaisesRegex(ValueError, 'conservative flag'):
            dispatch.score(DATES, observed, reference, candidate, {DATES[0]: True}, groups)
        incomplete_groups = {d: k for d, k in groups.items() if d != DATES[0]}
        with self.assertRaisesRegex(ValueError, 'announcement group'):
            dispatch.score(DATES, observed, reference, candidate, (), incomplete_groups)
        candidate[DATES[0]] = np.array([1., 2., 3., np.nan])
        with self.assertRaisesRegex(ValueError, 'finite four-axis'):
            dispatch.score(DATES, observed, reference, candidate, (), groups)


if __name__ == '__main__':
    unittest.main()
