import unittest

import numpy as np

from scripts.lc_evidence import dispatch_joint_screen as screen
from scripts.lc_evidence import dispatch_quote_score as quote


def repeated(rows, actual, n=13):
    return [np.asarray(rows, dtype=float)] * n, np.tile(actual, (n, 1))


class QuoteScoreTests(unittest.TestCase):
    def test_center_reproduces_screen_and_keeps_same_branch(self):
        values, truth = repeated([[.05, .03, 999., .02], [.08, .05, -999., .02]],
                                 [.05, .05, 200., .02], n=22)
        values[-1] = np.asarray([[.05, .05, -999., -.02], [.05, .03, 999., .02]])
        result = quote.score(values, truth)
        self.assertEqual(result['columns'], ('P', 'Q', 'PQ', 'PQB'))
        self.assertEqual(result['n'], 22)
        self.assertIsNone(result['interval'])
        self.assertEqual(result['center']['close']['counts'], dict(P=22, Q=22, PQ=1, PQB=0))
        reference = np.stack([
            screen.masks(rows[:, [0, 1, 3]], y[[0, 1, 3]], np.ones(len(rows), dtype=bool)).any(0)
            for rows, y in zip(values, truth, strict=True)
        ])
        indices = [screen.COLS.index(k) for k in result['columns']]
        for mode in quote.MODES:
            expected = reference[:, screen.MODES.index(mode), :][:, indices]
            hits = result['center'][mode]['hits']
            self.assertEqual(hits.dtype, np.dtype(bool))
            np.testing.assert_array_equal(hits, expected)

    def test_interval_catches_interior_and_requires_a_common_branch(self):
        values, truth = repeated([[.05, .06, 999., .05], [.07, .06, -999., .02]],
                                 [.05, .09, 0., .02])
        values[-1] = np.asarray([[.05, .06, 999., .02]])
        lo, hi = np.full(13, .03), np.full(13, .10)
        result = quote.score(values, truth, lo, hi)
        self.assertEqual(result['center']['close']['counts'], dict(P=13, Q=0, PQ=0, PQB=0))
        self.assertEqual(result['interval']['close']['counts'], dict(P=13, Q=13, PQ=13, PQB=1))
        for edge in (lo, hi):
            edge_target = truth.copy()
            edge_target[:, 1] = edge
            self.assertEqual(quote.score(values, edge_target)['center']['close']['counts']['Q'], 0)

    def test_closed_flat_bin_and_strict_positive_and_negative_bins(self):
        eps = screen.EPS
        positive = np.nextafter(eps, np.inf)
        negative = np.nextafter(-eps, -np.inf)
        values, truth = repeated([[.05, 0., 0., .02]], [.05, 0., 0., .02])
        lo, hi = np.full(13, -eps), np.full(13, eps)
        for date, q in enumerate((positive, negative, eps, -eps, positive, negative)):
            values[date] = np.asarray([[.05, q, 0., .02]])
        hi[4], lo[5] = positive, negative
        result = quote.score(values, truth, lo, hi)
        for mode in quote.MODES:
            np.testing.assert_array_equal(result['center'][mode]['hits'][:6, 1],
                                          [False, False, True, True, False, False])
            np.testing.assert_array_equal(result['interval'][mode]['hits'][:6, 1],
                                          [False, False, True, True, True, True])

    def test_inclusive_magnitude_boundary_and_singleton_interval(self):
        values, truth = repeated([[.05, .02, 0., .02]], [.05, .01, 0., .02])
        values[-1] = np.asarray([[.05, np.nextafter(.02, np.inf), 0., .02]])
        lo = hi = truth[:, 1]
        result = quote.score(values, truth, lo, hi)
        for mode in quote.MODES:
            np.testing.assert_array_equal(result['center'][mode]['hits'], result['interval'][mode]['hits'])
        self.assertEqual(result['center']['sign']['counts']['PQB'], 13)
        self.assertEqual(result['center']['close']['counts']['PQB'], 12)

    def test_interval_matches_enumeration_on_a_dyadic_grid(self):
        rng = np.random.default_rng(657)
        step = 1 / 1024
        bounds = np.sort(rng.integers(-40, 40, (13, 2)), axis=1)
        truth = rng.integers(-35, 35, (13, 4)) * step
        truth[:, 1] = bounds[:, 0] * step
        values = [rng.integers(-50, 50, (7, 4)) * step for _ in range(13)]
        values[0] = np.vstack((values[0], truth[0]))
        work = quote.score(values, truth, *(bounds.T * step))['interval']
        indices = [screen.COLS.index(k) for k in quote.COLS]
        for i, (lo, hi) in enumerate(bounds):
            rows = values[i][:, [0, 1, 3]]
            target = truth[i, [0, 1, 3]].copy()
            outcomes = []
            for q in range(lo, hi + 1):
                target[1] = q * step
                outcomes.append(screen.masks(rows, target, np.ones(len(rows), dtype=bool)).any(0))
            expected = np.asarray(outcomes).any(0)
            for mode in quote.MODES:
                np.testing.assert_array_equal(work[mode]['hits'][i],
                                              expected[screen.MODES.index(mode), indices])

    def test_complete_roster_and_ordered_finite_intervals(self):
        values, truth = repeated([[.05, .02, 0., .02]], [.05, .01, 0., .02])
        for rows, y, lo, hi in (
            (values[:-1], truth[:-1], None, None),
            (values, truth[:, :-1], None, None),
            ([np.empty((0, 4))] + values[1:], truth, None, None),
            (values, truth, np.zeros(13), None),
            (values, truth, np.zeros(12), np.ones(13)),
            (values, truth, np.full(13, .02), np.full(13, .03)),
            (values, truth, np.full(13, .03), np.full(13, .02)),
            (values, truth, np.zeros(13), np.full(13, np.nan)),
        ):
            with self.subTest(shape=y.shape, n=len(rows)), self.assertRaises(ValueError):
                quote.score(rows, y, lo, hi)
