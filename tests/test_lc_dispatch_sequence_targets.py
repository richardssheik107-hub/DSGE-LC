import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_sequence_targets as sequence


BASE = Path('synthetic-study') / 'delivery'
ROOT = Path('synthetic-study') / 'signed'


def fixture():
    time = np.arange(len(sequence.DAYS)) * .001
    truth = np.column_stack((time - .01, time + .02, -time, time + .03))
    route = np.column_stack((.02 + time, -.01 - time, .01 + time))
    apportioned = route*np.array([.6, .2, .2])
    clock = dict(plan=.01 + time, steel=truth[:, 1].copy(),
                 prior=np.array([d == '2026-04' for d in sequence.DAYS]))
    native = dict(zip(sequence.native.clock.FIELDS, apportioned.T, strict=True))
    return truth, route, clock, native


def sources(stack, truth, route, clock, native):
    return [stack.enter_context(patch.object(obj, name, return_value=result)) for obj, name, result in (
        (sequence.trace, 'load', (truth, None)), (sequence.stock, '_survey', None),
        (sequence.clock, 'observed', clock), (sequence.native, 'observed', route),
        (sequence.native.clock, 'observed', native),
    )]


class SequenceTargetsTests(unittest.TestCase):
    def test_full_calendar_and_separate_market_native_and_daily_measures(self):
        truth, route, clock, native = fixture()
        with ExitStack() as stack:
            load, survey, bulletin, routes, _ = sources(stack, truth, route, clock, native)
            result = sequence.targets(BASE, ROOT)
        load.assert_called_once_with(ROOT)
        survey.assert_called_once()
        self.assertEqual(survey.call_args.args[0], BASE)
        bulletin.assert_called_once_with(BASE)
        routes.assert_called_once_with(BASE)
        self.assertEqual(tuple(result), sequence.FIELDS)
        self.assertTrue(all(v.shape == (22,) for v in result.values()))
        for i, field in enumerate(('spot', 'output', 'stock', 'basis')):
            np.testing.assert_array_equal(result[field], truth[:, i])
        for i, field in enumerate(('sc', 'mica', 'salt')):
            np.testing.assert_array_equal(result[field], route[:, i])
        np.testing.assert_array_equal(result['plan'], clock['plan'])
        np.testing.assert_allclose(result['primary'], sum(native.values()))
        self.assertFalse(np.allclose(result['primary'], route.sum(1)))
        self.assertNotIn('2025-04', sequence.DAYS)
        for month in ('2025-05', '2026-05'):
            self.assertAlmostEqual(result['days'][sequence.DAYS.index(month)], np.log(30./31.))
        self.assertAlmostEqual(result['days'][sequence.DAYS.index('2026-06')], np.log(31./30.))

    def test_rejects_direction_or_clock_drift_without_dropping_an_episode(self):
        for kind in ('event', 'clock'):
            truth, route, clock, native = fixture()
            if kind == 'event':
                route[sequence.DAYS.index('2025-08'), 1] = .01
            else:
                clock['prior'][sequence.DAYS.index('2026-05')] = True
            with self.subTest(kind=kind), ExitStack() as stack:
                sources(stack, truth, route, clock, native)
                with self.assertRaisesRegex(ValueError, 'August native divergence|public printed bulletin clock'):
                    sequence.targets(BASE, ROOT)

    def test_rejects_primary_in_place_of_steel_and_incomplete_route_calendar(self):
        truth, route, clock, native = fixture()
        with ExitStack() as stack:
            clock['steel'] = sum(native.values())
            sources(stack, truth, route, clock, native)
            with self.assertRaisesRegex(ValueError, 'Same steel output definition'):
                sequence.targets(BASE, ROOT)
        truth, route, clock, native = fixture()
        with ExitStack() as stack:
            sources(stack, truth, route[:-1], clock, native)
            with self.assertRaisesRegex(ValueError, 'Complete own-route targets'):
                sequence.targets(BASE, ROOT)


if __name__ == '__main__':
    unittest.main()
