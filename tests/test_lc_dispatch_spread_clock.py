from fractions import Fraction
from math import ldexp, sqrt
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_spread_clock as spread


def paths(rows, endings):
    windows = [range(d - (len(v) == 512) - 1, d + 1) for v, d in zip(rows, endings, strict=True)]
    dates = {d: i for i, d in enumerate(sorted(set().union(*windows)))}
    letters = np.indices((8,) * len(dates)).reshape(len(dates), -1)
    values = []
    for row, window in zip(rows, windows, strict=True):
        index = np.zeros(letters.shape[1], dtype=int)
        for month in window:
            index = 8 * index + letters[dates[month]]
        values.append(row[index])
    return np.column_stack(values)


class SpreadClockTests(unittest.TestCase):
    def test_mixed_windows_match_exhaustive_fixed_center_maximum(self):
        rng = np.random.default_rng(688)
        rows = [rng.integers(-12, 13, size=n).astype(float) / 8 for n in (64, 512, 512)]
        dates = [-2, 0, 1]
        all_paths = paths(rows, dates)
        grids, scale, high = spread._grid(rows)
        squared, _ = spread._maximum(grids, dates, high // 2)
        center = (all_paths.min() + all_paths.max()) / 2
        direct = np.square(all_paths - center).sum(axis=1).max()
        self.assertEqual(squared / scale**2, direct)
        bound = spread.envelope(rows, dates)
        self.assertGreaterEqual(bound, np.std(all_paths, axis=1, ddof=0).max())
        self.assertLessEqual(bound, np.nextafter(sqrt(direct / len(rows)), np.inf))

    def test_overlapping_and_gapped_months_have_different_upper_bounds(self):
        previous = (np.arange(64) % 8 != 0).astype(float)
        earliest_pair = 1. + (np.arange(64) // 8 != 0)
        earliest_triple = 1. + (np.arange(512) // 64 != 0)
        middle_triple = 1. + ((np.arange(512) // 8) % 8 != 0)
        self.assertAlmostEqual(spread.envelope([previous, earliest_pair], [0, 1]), sqrt(.5))
        self.assertAlmostEqual(spread.envelope([previous, earliest_triple], [0, 2]), sqrt(.5))
        self.assertEqual(spread.envelope([previous, middle_triple], [0, 2]), 1.)
        self.assertEqual(spread.envelope([previous, earliest_triple], [0, 10**12]), 1.)

    def test_bound_can_exceed_every_attainable_path_standard_deviation(self):
        ending = (np.arange(64) % 8 != 0).astype(float)
        opening = (np.arange(64) // 8 != 0).astype(float)
        rows, dates = [ending, opening], [0, 1]
        self.assertEqual(np.std(paths(rows, dates), axis=1, ddof=0).max(), 0.)
        self.assertEqual(spread.envelope(rows, dates), .5)

    def test_search_improves_the_fixed_midpoint_and_rounds_up(self):
        rows = [np.zeros(64), np.zeros(512), np.full(64, 3.)]
        result = spread.envelope(rows, [1, 2, 3])
        self.assertLess(result, 1.5)
        self.assertAlmostEqual(result, sqrt(2.), delta=1.e-13)
        self.assertGreaterEqual(Fraction(result)**2, 2)
        translated = [row + 2.**45 for row in rows]
        self.assertEqual(spread.envelope(translated, [1, 2, 3]), result)

    def test_extreme_dyadic_levels_do_not_overflow_or_underflow_when_squared(self):
        for magnitude in (ldexp(1., -1074), np.finfo(float).max):
            with self.subTest(magnitude=magnitude):
                rows = [np.full(64, -magnitude), np.full(512, magnitude)]
                self.assertEqual(spread.envelope(rows, [0, 1]), magnitude)
        self.assertEqual(spread.envelope([np.arange(64, dtype=float)], [0]), 0.)

    def test_invalid_input_is_rejected(self):
        good = np.zeros(64)
        for rows, ends in (([], []), ([good], []), ([good, good], [3, 3]), ([good, good], [3, 2]),
                           ([good], [1.]), ([good], [True]), ([good[:8]], [1]),
                           ([good.reshape(8, 8)], [1]), ([good.astype(int)], [1]), ([good + np.nan], [1])):
            with self.subTest(ends=ends), self.assertRaises(ValueError):
                spread.envelope(rows, ends)
