from fractions import Fraction
from math import nextafter
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_headroom_rate as headroom


class HeadroomRateTests(TestCase):
    def test_mixed_ore_and_slot_cut_binds(self):
        answer = headroom.rate([1, 1, 1], [2, 12, 12], [1, 1, 1], [100, 4, 4], 8)
        self.assertEqual(answer, .5)

    def test_single_line_floor_binds_with_aggregate_slack(self):
        answer = headroom.rate([7, 1, 1], [8, 9, 9], [1, 4, 4], [8, 0, 0], 5)
        self.assertEqual(answer, .75)

    def test_zero_full_and_empty_cases(self):
        self.assertEqual(headroom.rate([0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], 0), 0.)
        self.assertEqual(headroom.rate([1, 1, 1], [2, 2, 2], [1, 1, 1], [1, 1, 1], 6), 1.)
        self.assertIsNone(headroom.rate([1, 1, 1], [2, 2, 2], [1, 1, 1], [1, 1, 1], 7))
        self.assertIsNone(headroom.rate([3, 0, 0], [2, 2, 2], [1, 1, 1], [9, 1, 1], 0))
        self.assertIsNone(headroom.rate([3, 0, 0], [4, 2, 2], [1, 1, 1], [0, 1, 1], 0))

    def test_nonrepresentable_solution_rounds_to_a_feasible_float(self):
        answer = headroom.rate([1, 0, 0], [3, 0, 0], [0, 0, 0], [3, 0, 0], 1)
        self.assertIsInstance(answer, float)
        self.assertGreater(Fraction(answer), Fraction(1, 3))
        self.assertLess(Fraction(nextafter(answer, 0.)), Fraction(1, 3))

    def test_independent_bisection_on_direct_output_limits(self):
        rng = np.random.default_rng(709)
        for i in range(150):
            lo, base, spare = rng.integers(0, 11, (3, 3)) / 4.
            hi = lo + rng.integers(0, 12, 3) / 4.
            target = rng.integers(0, 32) / 4.

            def meets_limits(a):
                top = np.minimum(hi, base+a*spare)
                return np.all(lo <= top) and top.sum() >= target

            with self.subTest(case=i):
                answer = headroom.rate(lo, hi, base, spare, target)
                if not meets_limits(1.):
                    self.assertIsNone(answer)
                    continue
                lower, upper = 0., 1.
                for _ in range(45):
                    mid = (lower+upper)/2
                    if meets_limits(mid):
                        upper = mid
                    else:
                        lower = mid
                self.assertAlmostEqual(answer, upper, places=12)

    def test_rejects_malformed_inputs(self):
        data = [[0, 0, 0], [1, 1, 1], [0, 0, 0], [1, 1, 1], 1.]
        for i, bad in [(0, [0, -1, 0]), (1, [1, np.inf, 1]), (2, [0, 0]),
                       (3, [1+0j, 1, 1]), (4, [1]), (4, -1.)]:
            with self.subTest(field=i), self.assertRaises(ValueError):
                row = data.copy()
                row[i] = bad
                headroom.rate(*row)
