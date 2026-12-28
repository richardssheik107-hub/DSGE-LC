from fractions import Fraction
from itertools import product
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_draw_count as draw


def exhaustive_calendar(events, dates):
    windows = [tuple(range(d - (len(e) == 512) - 1, d + 1)) for e, d in zip(events, dates, strict=True)]
    distinct = sorted(set().union(*windows))
    position = {month: j for j, month in enumerate(distinct)}
    slots = [[position[d] for d in window] for window in windows]
    counts = [0] * (len(dates) + 1)
    for letters in product(range(8), repeat=len(distinct)):
        hits = 0
        for event, indices in zip(events, slots, strict=True):
            row = 0
            for i in indices:
                row = row * 8 + letters[i]
            hits += int(event[row])
        counts[hits] += 1
    return np.array(counts) / 8**len(distinct)


def exhaustive_independent(events):
    p = [Fraction(int(np.count_nonzero(v)), len(v)) for v in events]
    counts = [Fraction(0)] * (len(p) + 1)
    for draw in product((False, True), repeat=len(p)):
        mass = Fraction(1)
        for hit, chance in zip(draw, p, strict=True):
            mass *= chance if hit else 1 - chance
        counts[sum(draw)] += mass
    return np.array(counts, dtype=float)


class DrawCountTests(unittest.TestCase):
    def test_adjacent_two_letter_windows_share_their_overlap(self):
        first = np.arange(64) % 8 == 0
        second = np.arange(64) // 8 == 0
        np.testing.assert_array_equal(draw.pmf([first, second], [10, 11], True), [7 / 8, 0., 1 / 8])
        np.testing.assert_array_equal(draw.pmf([first, second], [10, 11], False), [49 / 64, 14 / 64, 1 / 64])

    def test_a_missing_month_advances_the_calendar_without_scoring(self):
        previous = np.arange(64) % 8 == 0
        oldest = np.arange(512) // 64 == 0
        middle = (np.arange(512) // 8) % 8 == 0
        linked, independent = [7 / 8, 0., 1 / 8], [49 / 64, 14 / 64, 1 / 64]
        np.testing.assert_array_equal(draw.pmf([previous, oldest], [10, 12], True), linked)
        np.testing.assert_array_equal(draw.pmf([previous, middle], [10, 12], True), independent)
        np.testing.assert_array_equal(draw.pmf([previous, oldest], [10, 13], True), independent)
        np.testing.assert_array_equal(draw.pmf([previous, oldest], [10, 10**12], True), independent)

    def test_mixed_branch_order_matches_exhaustive_calendar_draws(self):
        rng = np.random.default_rng(684)
        events = [rng.random(k) < p for k, p in ((64, .21), (512, .41), (512, .65))]
        dates = [-2, 0, 1]
        expected = [exhaustive_independent(events), exhaustive_calendar(events, dates)]
        for shared, reference in zip((False, True), expected, strict=True):
            with self.subTest(shared=shared):
                result = draw.pmf(events, dates, shared)
                np.testing.assert_array_equal(result, reference)
                self.assertEqual(result.sum(), 1.)
                self.assertEqual(np.dot(np.arange(4), result), sum(np.mean(v) for v in events))

    def test_empty_deterministic_and_single_month_distributions(self):
        for shared in (False, True):
            np.testing.assert_array_equal(draw.pmf([], [], shared), [1.])
            np.testing.assert_array_equal(draw.pmf([np.arange(512) < 3], [0], shared), [509 / 512, 3 / 512])
            events = [np.ones(64, dtype=bool), np.zeros(512, dtype=bool), np.ones(512, dtype=bool)]
            np.testing.assert_array_equal(draw.pmf(events, [5, 9, 10], shared), [0., 0., 1., 0.])

    def test_bad_grids_and_calendar_inputs_are_rejected(self):
        good = np.ones(64, dtype=bool)
        for events, dates, shared in (([good], [], True), ([good, good], [1, 1], True),
                                      ([good, good], [2, 1], False), ([good], [1.], True),
                                      ([good], [True], False), ([good], [1], 1), ([good[:8]], [1], True),
                                      ([good.reshape(8, 8)], [1], False), ([good.astype(int)], [1], True)):
            with self.subTest(dates=dates, shared=shared), self.assertRaises(ValueError):
                draw.pmf(events, dates, shared)
