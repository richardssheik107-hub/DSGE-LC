"""Synthetic branch and date checks for the fixed-title accounting screen."""
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_fixed_title as title


def branch(seller, client=0., held=0., flex=4.):
    return (seller + client + held, seller, client, held, 1., .01, flex)


def opportunities(branches, matched, amount=0.):
    return title.indicators(np.array(branches), amount, np.array(matched, dtype=bool))


class FixedTitleTests(TestCase):
    def test_intersection_and_union_are_computed_on_each_branch(self):
        branches = [branch(-.5), branch(.5), branch(0.), branch(-2.), branch(0.)]
        results = opportunities(branches, [True, True, True, True, False])
        expected = [[True, False, True, False, True],
                    [True, False, False, True, True],
                    [True, True, True, True, True],
                    [True, False, False, False, False],
                    [False, False, False, False, False]]
        for result in results.values():
            np.testing.assert_array_equal(result, expected)
            _, fixed, cut, increase, either = result.T
            np.testing.assert_array_equal(cut & increase, fixed)
            np.testing.assert_array_equal(cut | increase, either)
            self.assertFalse(result[-1].any())

    def test_title_relaxation_and_signs_must_apply_to_the_same_branch(self):
        inside_range = branch(0., client=1., held=-1., flex=0.)
        outside_range = branch(-2., flex=0.)
        results = opportunities([inside_range, outside_range], [True, False], amount=.75)
        self.assertTrue(results['range'][0, 1])
        self.assertFalse(results['physical'][0, 1])
        self.assertFalse(results['seller'][0, 1])
        mismatched = opportunities([inside_range, outside_range], [False, True], amount=.75)
        np.testing.assert_array_equal(mismatched['range'].any(axis=0), [True, False, False, False, False])

    def test_equal_date_weights_and_distinct_aggregated_intersection(self):
        small_date = opportunities([branch(-.5), branch(.5)] * 32, [True] * 64)
        large_date = opportunities([branch(0.)] * 512, [True] * 128 + [False] * 384)
        empty_date = opportunities([branch(0.)] * 64, [False] * 64)
        dates = {group: [empty_date] * n for group, n in title.GROUPS.items()}
        dates['build'][:2] = [small_date, large_date]

        result = title.aggregate(dates)
        expected = dict(support=[2, 1, 2, 2, 2], mass=[1.25, .25, .75, .75, 1.25])
        for name in title.TITLES:
            cell = result['build'][name]
            self.assertEqual(cell, expected)
            title.check_counts(cell, title.GROUPS['build'])
            self.assertEqual(result['draw'][name], dict(support=[0] * 5, mass=[0.] * 5))
            self.assertEqual(result['flat'][name], dict(support=[0] * 5, mass=[0.] * 5))
            counts = cell['support']
            self.assertGreater(counts[2] + counts[3], counts[1] + counts[4])

        dates['build'].pop()
        with self.assertRaisesRegex(ValueError, 'Every observed transition'):
            title.aggregate(dates)

    def test_check_counts_rejects_inconsistent_mass_and_support(self):
        valid = dict(support=[1, 0, 1, 1, 1], mass=[1., 0., .5, .5, 1.])
        title.check_counts(valid, 3)
        with self.assertRaisesRegex(ValueError, 'dyadic probability'):
            title.check_counts(dict(valid, mass=[1., 0., .1, .5, 1.]), 3)
        with self.assertRaisesRegex(ValueError, 'Nested support'):
            title.check_counts(dict(support=[1, 1, 0, 1, 1], mass=[1., 1., 0., 1., 1.]), 3)
        with self.assertRaisesRegex(ValueError, 'Union across histories'):
            title.check_counts(dict(valid, mass=[1., 0., .5, .25, 1.]), 3)
        with self.assertRaisesRegex(ValueError, 'Union across histories'):
            title.check_counts(dict(valid, support=[3, 0, 1, 1, 3]), 3)
