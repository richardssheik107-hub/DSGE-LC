from fractions import Fraction
from itertools import product
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_draw_moments as moments


def enumeration(months):
    draws = []
    n = len(months)
    support = [[tuple(Fraction(float(v)) for v in row) for row in month] for month in months]
    for draw in product(*support):
        x, y = zip(*draw, strict=True)
        xbar, ybar = sum(x) / n, sum(y) / n
        draws.append(sum((a - xbar) * (b - ybar) for a, b in zip(x, y, strict=True)) / n)
    mean = sum(draws) / len(draws)
    return {'mean': float(mean), 'variance': float(sum((x - mean)**2 for x in draws) / len(draws))}


class DrawMomentsTests(unittest.TestCase):
    def test_random_sample_centering_changes_both_moments(self):
        paired = np.array([[-1., -1.], [1., 1.]])
        result = moments.exact([paired, paired])
        self.assertEqual(result, {'mean': .5, 'variance': .25})
        self.assertIs(type(result['mean']), float)
        self.assertIs(type(result['variance']), float)

    def test_unequal_branch_counts_match_exact_cartesian_enumeration(self):
        rng = np.random.default_rng(684)
        for sizes in ([1, 2, 3, 4], [3, 1, 4, 2], [2, 3], [4, 2, 3], [1, 1, 1]):
            with self.subTest(sizes=sizes):
                blocks = [rng.integers(-8, 9, (k, 2)) / 8 for k in sizes]
                expected = enumeration(blocks)
                self.assertAlmostEqual(moments.exact(blocks)['mean'], expected['mean'], delta=2.e-15)
                self.assertAlmostEqual(moments.exact(blocks)['variance'], expected['variance'], delta=2.e-15)

    def test_global_price_and_output_translations_do_not_change_results(self):
        blocks = [np.array([[0., .25], [.5, -.75]]), np.array([[-.25, .75], [-.5, 0.], [1., -.25]]),
                  np.array([[.25, -.75]])]
        originals = [rows.copy() for rows in blocks]
        moved = [rows + [2.**40, -2.**42] for rows in blocks]
        expected = moments.exact(blocks)
        self.assertEqual(moments.exact(moved), expected)
        for a, b in zip(blocks, originals, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_opposite_within_month_correlations_need_stable_pair_variance(self):
        first = np.array([[-1., -1.], [1., 1.]])
        second = np.array([[-1., 1.], [1., -1.]])
        self.assertEqual(moments.exact([first, second]), {'mean': 0., 'variance': 0.})
        second[0, 1] += 2.**-28
        expected = enumeration([first, second])
        result = moments.exact([first, second])
        self.assertGreater(result['variance'], 0.)
        self.assertAlmostEqual(result['variance'] / expected['variance'], 1., delta=1.e-13)

    def test_reciprocal_axis_rescaling_avoids_large_intermediate_squares(self):
        blocks = [np.array([[1., 2.], [-1., .5]]), np.array([[.25, -.25], [-2., 0.], [.5, .5]])]
        exceptional = [np.ldexp(rows, [700, -700]) for rows in blocks]
        self.assertEqual(moments.exact(exceptional), moments.exact(blocks))

    def test_invalid_months_are_rejected(self):
        good = np.ones((1, 2))
        for blocks in ([], [good], [good, np.ones((0, 2))], [good, np.ones(2)],
                       [good, np.ones((1, 3))], [good, good * np.inf], [good, good + 1j]):
            with self.subTest(blocks=blocks), self.assertRaises(ValueError):
                moments.exact(blocks)
