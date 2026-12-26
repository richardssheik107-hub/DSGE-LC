"""Synthetic joint-support and private-release checks for #516."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_quadrant as q


def ledger(d):
    lag = 3 if d == q.news.DELAYED else 2
    opening = q.months('2024-06', d)[-lag-1]
    n = 64 if lag == 3 else 8
    rows = []
    for parent in range(n):
        for branch in range(8):
            rows.append(dict(date=d, layer=lag-2, opening_month=opening, parent=parent,
                             root_pair=parent//(n//8), branch=branch, p_spot=1., p_q=1.,
                             p_forward=1., p_planned=1., p_physical=1., c_physical=1.,
                             c_spot=1., c_q=1., c_inv=1., c_earmarked=0., c_client=0., c_forward=1.))
    return rows


def full():
    rows = {}
    for d in q.DATES:
        n = 512 if d == q.news.DELAYED else 64
        rows[d] = dict(branch=dict(n=n, same=n if n==512 else 0, up_down=0, ties=0),
                       mean={k: [1., -1.] for k in q.TRANSFORMS},
                       joint={s: {k: True for k in q.TRANSFORMS} for s in q.SURVEYS})
    return dict(series=rows, missing={})


class Quadrant(unittest.TestCase):
    def test_closed_degenerate_hulls(self):
        for points in ([[0, 0]], [[0, 3], [0, -5], [0, 3]], [[1, 0], [-1, 0], [0, 1]],
                       [[2, 1], [-2, 2], [-1, -3]]):
            self.assertTrue(q.contains_zero(points))
            self.assertTrue(q.contains_zero(points[::-1]))
        for points in ([[0, 2]], [[1, 0], [1, 0]], [[1, 1], [2, 2]], [[1, 1], [-1, 2]]):
            self.assertFalse(q.contains_zero(points))

    def test_marginal_ranges_are_not_joint_support(self):
        # Both coordinates span zero, but their sum is always strictly positive.
        self.assertFalse(q.contains_zero([[-1., 2.], [2., -1.], [3., 3.]]))
        self.assertFalse(q.contains_zero([[-1., 1.e-14], [1., 1.e-14], [0., 1.]]))

    def test_joint_weights_depend_on_transformation(self):
        # Reciprocal gross growth. The two means of levels have ratio one.
        # The gross ratios sum to 2.5 on each path, making (1,1) unattainable.
        out = q.geometry([[2., 1., 1., 2.], [1., 2., 2., 1.]], [0., 0.])
        self.assertEqual(out['joint'], dict(mean_log=True, log_mean_ratio=False,
                                            log_ratio_means=True))
        np.testing.assert_allclose(out['mean']['log_ratio_means'], [0., 0.])
        self.assertTrue(min(out['mean']['log_mean_ratio']) > 0.)

    def test_log_order_can_change_month_mean_direction(self):
        x = q.geometry([[1., 1., .5, .5], [1., 1., 1.8, .5]], [0., 0.])
        self.assertLess(x['mean']['mean_log'][0], 0.)
        self.assertGreater(x['mean']['log_mean_ratio'][0], 0.)

    def test_reject_malformed_cells(self):
        for p in ([], [[1, 2, 3]], [[np.nan, 1.]], [[1., np.inf]]):
            with self.assertRaises(ValueError):
                q.contains_zero(p)
        with self.assertRaises(ValueError):
            q.geometry([[0., 1., 1., 1.]], [0., 0.])

    def test_dead_band_does_not_drop_ties(self):
        rows = [[1., -1.], [-1., -1.], [1.e-10, -1.], [1., 0.], [-1., 1.]]
        self.assertEqual(q.flags(rows), dict(n=5, same=1, up_down=1, ties=2))

    def test_actual_lag_and_path_order(self):
        for d in ('2025-05', q.news.DELAYED):
            rows = ledger(d)
            q.levels(rows, d)
            rows[0], rows[1] = rows[1], rows[0]
            with self.assertRaises(ValueError):
                q.levels(rows, d)
            rows[0], rows[1] = rows[1], rows[0]
            rows[0]['opening_month'] = '2000-01'
            with self.assertRaises(ValueError):
                q.levels(rows, d)

    def test_december_overlap_requires_matching_child_and_parent(self):
        good = {d: ledger(d) for d in ('2026-02', '2026-03')}
        bad = {d: 64 for d in q.DATES if d not in good}
        actual = {s: {d: [0., 0.] for d in good} for s in q.SURVEYS}
        self.assertIsNone(q.counts(q.design(good, bad, actual)))
        good['2026-02'][-1]['c_spot'] = 2.
        with self.assertRaisesRegex(ValueError, 'matching February'):
            q.design(good, bad, actual)

    def test_months_are_equally_weighted(self):
        case = full()
        stats = q.counts(case)
        cells = stats['branch_units_512_per_month']
        self.assertEqual(cells['same'] / cells['n'], 1/22)
        self.assertEqual(stats['month_mean']['mean_log']['up_down'], 22)
        self.assertEqual(stats['joint_months']['primary']['log_ratio_means'], 22)
        case['series'][q.news.DELAYED]['branch']['n'] = 64
        with self.assertRaises(ValueError):
            q.counts(case)

    def test_public_result_excludes_incomplete_models_and_private_values(self):
        for family in (489, 495):
            cases = {f'i{i}_{m}': full() for i, m in q.news.arrival.keys()}
            cases['i1_free']['series'].pop(q.DATES[0])
            a = dict(id=516, family=family, cases=cases,
                     actual={s: {d: [2.23, -1.] for d in q.DATES} for s in q.SURVEYS})
            out = q.publish(a, deepcopy(a))
            self.assertNotIn('i1_free', out['models'])
            self.assertNotIn('2.23', str(out))
            self.assertNotIn(q.DATES[0], str(out))
            b = deepcopy(a)
            b['actual']['primary'][q.DATES[0]][0] += 1.
            with self.assertRaisesRegex(ValueError, 'A/B'):
                q.publish(a, b)

    def test_closed_adapter_with_empty_synthetic_ledgers(self):
        from scripts.lc_evidence import delivery_closure_verify as closed
        obs = {d: dict(spot=0., primary=0., steel=0.) for d in q.DATES}
        gaps = {d: 64 for d in q.DATES}
        with patch.object(q.news.market, 'panel', return_value=obs), \
                patch.object(closed, 'observations', return_value=({}, gaps)) as load:
            data = q.run(None, None, 495, 'B', [], q.fingerprints([]))
        self.assertEqual(load.call_count, 4)
        self.assertEqual(q.publish(data, data)['models'], {})


if __name__ == '__main__':
    unittest.main()
