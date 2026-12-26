"""#521 synthetic aggregation counterexamples. No signed or licensed outcomes."""
from copy import deepcopy
from fractions import Fraction as F
from math import log
import unittest

import numpy as np

from scripts.lc_evidence import delivery_route_aggregation as agg


def aggregate(levels, weights):
    a, b, c, d = np.asarray(weights) @ np.asarray(levels, dtype=float)
    return log(c*b/(a*d))


class RouteAggregation(unittest.TestCase):
    def test_ratio_after_summing_can_escape_every_path(self):
        levels = [[2, 1, 4, 2], [1, 2, 1, 2]]
        result = agg.bounds(levels)
        self.assertEqual(result['branch'], (0, 0))
        bumped = aggregate(levels, [.5, .5])
        self.assertAlmostEqual(bumped, log(1.25))
        self.assertGreater(bumped, result['branch'][1])
        self.assertGreater(result['outer'][1], bumped)
        self.assertAlmostEqual(float(result['equal'][0]), bumped)
        target = (F(22, 100), F(23, 100))
        self.assertEqual(agg.status(result['branch'], target), 'separated')
        self.assertEqual(agg.status(result['outer'], target), 'not_excluded')

    def test_lower_escape_and_distinct_denominator_tilt(self):
        levels = [[2, 1, 2, 1], [1, 2, 2, 4]]
        result = agg.bounds(levels)
        self.assertEqual(result['branch'], (0, 0))
        self.assertLess(aggregate(levels, [.5, .5]), 0.)
        self.assertLess(result['outer'][0], aggregate(levels, [.5, .5]))
        # Same branch log changes, different levels, different equal-weight change.
        self.assertNotAlmostEqual(aggregate(levels, [.5, .5]), aggregate([[2, 1, 2, 1], [2, 4, 4, 8]], [.5, .5]))

    def test_nonuniform_weights_and_simplex_vertices(self):
        gen = np.random.default_rng(521)
        levels = np.exp(gen.normal(0., .4, size=(64, 4)))
        lo, hi = agg.bounds(levels)['outer']
        for weights in np.vstack([np.eye(64), gen.dirichlet(np.ones(64), size=40)]):
            value = aggregate(levels, weights)
            self.assertTrue(lo <= value <= hi)

    def test_constant_denominator_growth(self):
        # b=log(1)=0 exactly for both paths, regardless of the parent scale.
        result = agg.bounds([[10, 2, 4, 2], [1, 3, 4, 3]])
        self.assertEqual(result['radius'], 0)
        self.assertEqual(result['branch'], result['outer'])

    def test_enclosure_and_tolerance(self):
        for z in (F(1, 11), F(1), F(17, 5)):
            lo, hi = agg.logarithm(z)
            low, high = agg.outward((lo, hi))
            self.assertTrue(low <= lo <= hi <= high)
        edge = agg.EPS
        self.assertEqual(agg.status((0, 0), (edge, 1)), 'uncertain')
        self.assertEqual(agg.status((0, 0), (0, 1)), 'uncertain')
        self.assertEqual(agg.status((0, 0), (edge*2, 1)), 'separated')
        self.assertEqual(agg.status((0, 0), (-1, 1)), 'not_excluded')
        with self.assertRaises(ValueError):
            agg.status((1, 0), (0, 1))

    def test_one_separated_coordinate_excludes_joint_fit(self):
        model = {k: agg.bounds([[1, 1, 1, 1]]) for k in ('q', 'c')}
        band = dict(q=(F(1), F(2)), c=(F(-1), F(1)), v=(F(0), F(3)))
        for result in agg.compare(model, band).values():
            self.assertEqual(result, dict(q='separated', c='not_excluded',
                                          v='uncertain', joint='separated'))

    def test_load_uses_two_separate_tilts(self):
        # Both Q and C are fixed in relative terms on each path. Aggregated
        # Q changes with mixture weights while aggregated C stays fixed.
        q = agg.bounds([[2, 1, 4, 2], [1, 2, 1, 2]])
        c = agg.bounds([[2, 1, 2, 1], [1, 2, 1, 2]])
        result = agg.compare(dict(q=q, c=c), dict(q=(0, 1), c=(-1, 1), v=(F(22, 100), F(23, 100))))
        self.assertEqual(result['equal']['v'], 'not_excluded')
        self.assertEqual(result['outer']['v'], 'not_excluded')

    def test_survey_ratios_are_exact_before_logs(self):
        first = {k: (F(1), F(1)) for k in agg.joint.data.capacity.COMPONENTS}
        last = dict(first, output=(F(2), F(3)), load=(F(2), F(3)))
        bands = agg.observed_band(first, last)
        self.assertEqual(bands['c'], (0, 0))
        self.assertEqual(bands['q'], bands['v'])
        self.assertAlmostEqual(float(bands['q'][0]), log(2))
        self.assertAlmostEqual(float(bands['q'][1]), log(3))

    def test_invalid_quantities_and_incomplete_branch_ledger(self):
        for levels in ([], [[1, 1]], [[0, 1, 1, 1]], [[-1, 1, 1, 1]], [[1, 1, np.nan, 1]]):
            with self.assertRaises(ValueError):
                agg.bounds(levels)
        with self.assertRaises(ValueError):
            agg.dated(None, [], [], [], '2025-05', '2025-03')

    def test_retain_missing_and_compare_replicas_for_both_sources(self):
        for family in (489, 495):
            cases = {f'i{i}_{m}': dict(failed=dict.fromkeys(agg.DATES, 'missing_pair'), series={})
                     for i, m in agg.joint.r.keys()}
            a = dict(id=521, version='A', family=family, cases=cases)
            b = deepcopy(a)
            b['version'] = 'B'
            self.assertEqual(agg.counts(a, b), {})
            b['cases']['i1_free']['failed'].pop(agg.DATES[0])
            with self.assertRaisesRegex(ValueError, 'replays'):
                agg.counts(a, b)
            a['cases']['i1_free']['failed'].pop(agg.DATES[0])
            with self.assertRaisesRegex(ValueError, 'calendar'):
                agg.counts(a, b)


if __name__ == '__main__':
    unittest.main()
