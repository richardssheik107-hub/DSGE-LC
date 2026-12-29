from itertools import product
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_error_support as support


def brute(events, dates):
    """Independent direct enumeration through the original #684 addresses."""
    k = dates[-1]-dates[0]+3
    letters = np.array(list(product(range(8), repeat=k)), dtype=np.int8)
    blank_levels = [np.zeros((len(event), 2)) for event in events]
    address = support.address.indices(letters, blank_levels, dates)
    matches = np.stack([event[address[:, i]] for i, event in enumerate(events)])
    return np.bincount(matches.sum(axis=0), minlength=len(events)+1).tolist()


class ErrorSupportTests(unittest.TestCase):
    def test_band_preserves_zero_and_endpoint_constraints(self):
        a = np.array([[-.1, -.1, -.1, -.1], [0., 0., 0., 0.], [.1, .1, .1, .1]])
        target = np.array([0., .0099, -.01, .0101])
        expected = [[False, False, True, False], [True, False, False, False],
                    [False, True, False, True]]
        np.testing.assert_array_equal(support.matches(a, target, 0.), expected)
        wider = [[True, True, True, False], [True, True, True, False],
                 [True, True, False, True]]
        np.testing.assert_array_equal(support.matches(a, target, .01), wider)

    def test_exhaustive_consecutive_delayed_address(self):
        rng = np.random.default_rng(781)
        events = [rng.random(64) < .31, rng.random(512) < .48]
        dates = (6, 7)
        out = support.counts_calendar(events, dates)
        self.assertEqual(out, brute(events, dates))
        self.assertEqual(out, support.original._calendar(events, dates)[0].tolist())
        self.assertEqual(sum(out), 8**4)

    def test_exhaustive_unscored_month_and_shared_conflict(self):
        first = np.arange(64) % 8 == 7
        second = np.arange(512) // 64 == 6
        events, dates = [first, second], (6, 8)
        out = support.counts_calendar(events, dates)
        self.assertEqual(out, brute(events, dates))
        self.assertEqual(sum(out), 8**5)
        stats, _ = support.summarize(events, dates)
        self.assertEqual(stats['months'], 2)
        self.assertEqual(stats['calendar']['maximum'], 1)
        self.assertEqual(stats['shared_loss'], 1)
        self.assertEqual(stats['calendar']['maximizing_paths'], str(2*8**4))
        self.assertEqual(stats['independent']['maximum'], 2)

    def test_irrelevant_gap_letters_count_in_whole_sequence(self):
        events, dates = [np.ones(64, dtype=bool), np.ones(64, dtype=bool)], (6, 10)
        self.assertEqual(support.counts_calendar(events, dates), [0, 0, 8**7])

    def test_minimal_subset_allows_overlaps(self):
        flags = {name: ('spot' in keys or {'stock', 'basis'} <= keys)
                 for name, keys in support.GROUPS.items()}
        self.assertEqual(support.minimal(flags), ['spot', 'stock+basis'])

    def test_calendar_integers_exceed_int64(self):
        ends = tuple(range(22))
        events = [np.ones(64, dtype=bool)]*22
        hist = support.counts_calendar(events, ends)
        self.assertEqual(hist[-1], 8**24)
        self.assertGreater(hist[-1], np.iinfo(np.int64).max)
        self.assertEqual(hist[:-1], [0]*22)
