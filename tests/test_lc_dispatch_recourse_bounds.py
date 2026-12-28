from fractions import Fraction
from unittest import TestCase

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import dispatch_recourse_bounds as recourse
from tests.lc_live_highs import setUpModule


class RecourseBoundsTests(TestCase):
    def test_dated_stock_caps_and_open_boundaries(self):
        result = recourse.envelope(
            [2., 2., 2., 5., 3.],
            [[2., 2.], [1., 1.], [2., 2.], [0., 0.], [2., 1.]],
            [[2., 1.], [2.5, 1.], [1., 3.], [3., 1.], [2., 2.]],
            [[0., 1.], [0., 10.], [1., 0.], [0., 0.], [1., 1.]],
        )
        np.testing.assert_array_equal(result['first'], [1., .5, 1., 1., 1.])
        np.testing.assert_array_equal(result['both'], [1., .5, .75, 1., 1.])
        np.testing.assert_array_equal(result['pass_first'], [False, False, True, True, True])
        np.testing.assert_array_equal(result['pass_both'], [False, False, False, True, True])
        np.testing.assert_array_equal(result['need_first'], [0., .5, 0., 0., 0.])
        np.testing.assert_array_equal(result['need_both'], [1., 1.5, 2., 0., 1.])
        self.assertEqual(result['pass_both'].dtype, np.dtype(bool))

    def test_independent_linear_programs(self):
        opening = np.array([1., 3., 1.5, 8., 2.])
        arrivals = np.array([[3., 1.], [2., 4.], [6., 5.], [0., 2.], [0., 3.]])
        use = np.array([[2., 2.5], [2., 3.], [3., 4.], [3., 4.], [1., 2.]])
        capacity = np.array([[0., 3.], [2., 1.], [.2, .1], [0., 1.], [.5, 0.]])
        result = recourse.envelope(opening, arrivals, use, capacity)

        for row in range(len(opening)):
            for n, horizon in [(1, 'first'), (2, 'both')]:
                with self.subTest(row=row, horizon=horizon):
                    received = arrivals[row, :n]
                    used = use[row, :n]
                    upper = np.column_stack((received.cumsum(), -np.tri(n)))
                    rhs = opening[row] + (received-used).cumsum()
                    physical = [(0., min(u, cap)) for u, cap in zip(used, capacity[row, :n])]
                    sup = linprog([-1., *np.zeros(n)], A_ub=upper, b_ub=rhs,
                                  bounds=[(0., 1.), *physical])
                    self.assertTrue(sup.success, sup.message)
                    self.assertAlmostEqual(result[horizon][row], -sup.fun)

                    strict = linprog([*np.zeros(n+1), -1.], A_ub=np.column_stack((upper, np.ones(n))),
                                     b_ub=rhs, bounds=[(1., 1.), *physical, (None, None)])
                    self.assertTrue(strict.success, strict.message)
                    self.assertEqual(result[f'pass_{horizon}'][row], -strict.fun > 1e-10)

                    minimum = linprog([0., *np.ones(n)], A_ub=upper, b_ub=rhs,
                                      bounds=[(1., 1.), *((0., u) for u in used)])
                    self.assertTrue(minimum.success, minimum.message)
                    self.assertAlmostEqual(result[f'need_{horizon}'][row], minimum.fun)

    def test_strict_stock_uses_the_exact_input_balances(self):
        result = recourse.envelope([1e16, 1e16], [[1., 0.], [1., 0.]],
                                   [[1e16, 0.], [1e16, 0.]], [[0., 0.], [1e-15, 0.]])
        np.testing.assert_array_equal(result['both'], [1., 1.])
        np.testing.assert_array_equal(result['pass_both'], [False, True])

    def test_reporting_bounds_round_outward(self):
        result = recourse.envelope([1., 1.], [[3., 0.], [1e16, 0.]],
                                   [[3., 0.], [1e16, 0.]], [[0., 0.], [0., 0.]])
        self.assertGreaterEqual(Fraction(result['both'][0]), Fraction(1, 3))
        self.assertLessEqual(Fraction(result['need_both'][1]), 10**16-1)

    def test_rejects_illegal_original_ledger_and_flows(self):
        examples = (
            ([0.], [[2., 1.]], [[1., 1.]], [[0., 0.]]),
            ([1.], [[0., 2.]], [[1., 1.]], [[1., 1.]]),
            ([1.], [[2., 0.]], [[1., 2.]], [[1., 1.]]),
            ([1.], [[2., -1.]], [[1., 1.]], [[0., 0.]]),
            ([1.], [[2., 1.]], [[1., 1.]], [[0., np.inf]]),
            ([1.], [[2., 1.]], [[1., 1.]], [[0., -1.]]),
            ([1.], [[2., 1.]], [[1.+0j, 1.]], [[0., 0.]]),
            ([1.], [[2., 1.]], [[1., 1.]], [[0., 0., 0.]]),
        )
        for i, inputs in enumerate(examples):
            with self.subTest(i=i), self.assertRaises(ValueError):
                recourse.envelope(*inputs)
