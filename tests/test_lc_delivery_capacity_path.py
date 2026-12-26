"""Synthetic #509 checks for one trajectory through the monthly level boxes."""

from itertools import combinations
import unittest

import numpy as np

from scripts.lc_evidence.delivery_capacity_joint import panel_bound
from tests.lc_live_highs import setUpModule  # Isolate the process-wide HiGHS scheduler.


def box(q, c):
    return {'q': q, 'c': c}


def point(q, c):
    return box((q, q), (c, c))


def array(*rows):
    return np.asarray(rows, dtype=float)


def two_month_vertex_distance(branches, start, middle, end):
    """Solve a tiny independent LP by intersecting five active constraints.

    The variables are the two mixtures' second-branch probabilities, the
    middle q and c levels, and the common residual maximum.
    """
    lower = np.zeros(4)
    upper = np.ones(4)
    lower[2:], upper[2:] = np.asarray(middle).T
    collars = np.column_stack([np.eye(4), np.zeros(4)])
    normals = [*collars, *(-collars), [0., 0., 0., 0., -1.]]
    limits = [*upper, *(-lower), 0.]
    for month, data in enumerate(branches):
        for coordinate in (0, 1):
            residual = np.zeros(5)
            residual[month] = data[1, coordinate] - data[0, coordinate]
            residual[2 + coordinate] = -1 if month == 0 else 1
            constant = data[0, coordinate] + (start[coordinate] if month == 0 else -end[coordinate])
            for sign in (-1, 1):
                row = sign * residual
                row[-1] = -1
                normals.append(row)
                limits.append(-sign * constant)
    normals, limits = np.asarray(normals), np.asarray(limits)
    best = np.inf
    for active in combinations(range(len(limits)), 5):
        active = list(active)
        try:
            candidate = np.linalg.solve(normals[active], limits[active])
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(candidate).all() and np.all(normals @ candidate <= limits + 1.e-11):
            best = min(best, candidate[-1])
    if not np.isfinite(best):
        raise AssertionError('Tiny independent LP has no feasible vertex')
    return max(0., best)


class DeliveryCapacityPath(unittest.TestCase):
    def assertBound(self, result, value, dates):
        self.assertTrue(np.isfinite([result['lo'], result['hi']]).all())
        self.assertLessEqual(-1.e-12, result['lo'])
        self.assertLessEqual(result['lo'], result['hi'] + 1.e-12)
        self.assertLessEqual(result['lo'], value + 2.e-10)
        self.assertGreaterEqual(result['hi'], value - 2.e-10)
        self.assertAlmostEqual(result['lo'], value, delta=2.e-9)
        self.assertAlmostEqual(result['hi'], value, delta=2.e-9)
        self.assertEqual(tuple(result['dates']), tuple(dates))

    def test_same_middle_level_can_fail_with_both_months_individually_feasible(self):
        dates = ('2024-08', '2024-09')
        monthly = {dates[0]: array((2., 0.)), dates[1]: array((0., 0.))}
        levels = {'2024-07': point(0., 0.), '2024-08': box((0., 2.), (0., 0.)),
                  '2024-09': point(0., 0.)}
        for date in dates:
            separate = panel_bound({date: monthly[date]}, levels, axes=(0,))
            self.assertBound(separate, 0., (date,))
            self.assertEqual(separate['status'], 'within_tolerance')
        joint = panel_bound(monthly, levels, axes=(0,))
        self.assertBound(joint, 1., dates)
        self.assertEqual(joint['status'], 'separated')
        self.assertBound(panel_bound(monthly, levels, axes=(1,)), 0., dates)
        self.assertBound(panel_bound(monthly, levels), 1., dates)

    def test_q_and_c_can_each_pass_with_no_shared_monthly_mixture(self):
        # Along the branch segment c=2q, observation (1,3) misses the
        # joint trajectory by 1/3. Either coordinate can fit on its own.
        monthly = {'2024-08': array((0., 0.), (2., 4.))}
        levels = {'2024-07': point(0., 0.), '2024-08': point(1., 3.)}
        for axes in ((0,), (1,)):
            result = panel_bound(monthly, levels, axes=axes)
            self.assertBound(result, 0., monthly)
            self.assertEqual(result['status'], 'within_tolerance')
        result = panel_bound(monthly, levels)
        self.assertBound(result, 1. / 3., monthly)
        self.assertEqual(result['status'], 'separated')

    def test_zero_residual_can_use_a_different_mixture_each_month(self):
        monthly = {'2024-08': array((0., 0.), (4., 2.)),
                   '2024-09': array((0., 0.), (4., 2.))}
        levels = {'2024-07': point(0., 0.), '2024-08': point(1., .5),
                  '2024-09': point(4., 2.)}
        result = panel_bound(monthly, levels)
        self.assertBound(result, 0., monthly)
        self.assertEqual(result['status'], 'within_tolerance')

    def test_month_order_and_year_rollover_still_use_one_continuous_path(self):
        # Fixed endpoints sum to zero; the three demanded q changes sum to
        # three. A shared level path can attain max residual one, via all zeroes.
        monthly = {'2025-02': array((1., 0.)), '2024-12': array((1., 0.)),
                   '2025-01': array((1., 0.))}
        levels = {'2025-02': point(0., 0.), '2025-01': box((-1., 2.), (-1., 1.)),
                  '2024-11': point(0., 0.), '2024-12': box((-1., 2.), (-1., 1.))}
        self.assertBound(panel_bound(monthly, levels), 1., sorted(monthly))

    def test_tolerance_band_is_applied_to_the_certified_panel_gap(self):
        levels = {'2024-07': point(0., 0.), '2024-08': point(0., 0.)}
        for delta, expected in ((2.5e-9, 'within_tolerance'), (4.e-8, 'separated')):
            with self.subTest(delta=delta):
                monthly = {'2024-08': array((delta, 0.))}
                result = panel_bound(monthly, levels)
                self.assertBound(result, delta, monthly)
                self.assertEqual(result['status'], expected)

    def test_bounds_match_independent_vertex_enumeration(self):
        cases = [
            (array((0., 1.), (2., 3.)), array((-2., -1.), (0., 1.)),
             (0., 0.), ((0., 2.), (-1., 2.)), (0., 0.)),
            (array((-.5, 2.), (1.5, -1.)), array((0., -2.), (1.5, 1.)),
             (.25, -.5), ((0., 1.), (.25, .75)), (1.25, 2.)),
            (array((3., 1.), (3., 1.)), array((-2., 2.), (2., 4.)),
             (1., 0.), ((1., 2.), (0., .5)), (-1., 2.5)),
        ]
        dates = ('2024-08', '2024-09')
        for left, right, start, mid, end in cases:
            with self.subTest(left=left, right=right):
                bounds = {'2024-07': point(*start), '2024-08': box(*mid), '2024-09': point(*end)}
                series = dict(zip(dates, (left, right), strict=True))
                expected = two_month_vertex_distance((left, right), start, mid, end)
                self.assertBound(panel_bound(series, bounds), expected, dates)

    def test_rejects_missing_level_or_noncontiguous_transition_dates(self):
        complete = {'2024-07': point(0., 0.), '2024-08': point(0., 0.),
                    '2024-09': point(0., 0.), '2024-10': point(0., 0.)}
        empty = {}
        missing_prior = {'2024-08': point(0., 0.)}
        consecutive = {'2024-08': array((0., 0.))}
        noncontiguous = {'2024-08': array((0., 0.)), '2024-10': array((0., 0.))}
        for series, levels in ((empty, complete), (consecutive, missing_prior), (noncontiguous, complete)):
            with self.subTest(series=series), self.assertRaises(ValueError):
                panel_bound(series, levels)


if __name__ == '__main__':
    unittest.main()
