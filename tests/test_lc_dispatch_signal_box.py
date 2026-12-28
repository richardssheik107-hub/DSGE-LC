"""Synthetic tests for the one-signal box projection."""
from fractions import Fraction
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_signal_box as projection


class SignalBoxTests(unittest.TestCase):
    def test_ranks_signs_and_saturated_coordinates(self):
        cases = (
            ((0, 0), 7, (0., 0.)),
            ((0, -4), 4, (0., -1.)),
            ((4, 0), -13, (-1., 0.)),
            ((3, -4), 0, (0., 0.)),
            ((3, -4), 5, (.6, -.8)),
            ((4, -1), Fraction(9, 2), (1., -.5)),
            ((4, -1), 5, (1., -1.)),
            ((4, -1), -5, (-1., 1.)),
            ((4, -1), 6, (1., -1.)),
            ((4, -1), -6, (-1., 1.)),
            ((-1, -4), Fraction(9, 2), (-.5, -1.)),
        )
        for row, target, expected in cases:
            with self.subTest(row=row, target=target):
                observed = projection.choose(row, target)
                self.assertEqual(observed.shape, (2,))
                self.assertEqual(observed.dtype, np.float64)
                np.testing.assert_array_equal(observed, expected)

    def test_target_projection_and_no_shorter_feasible_tangent(self):
        rng = np.random.default_rng(695)
        for row in rng.normal(size=(64, 2)):
            support = np.abs(row).sum()
            gap = rng.uniform(-1.3, 1.3)*support
            control = projection.choose(row, gap)
            np.testing.assert_allclose(row@control, np.clip(gap, -support, support), atol=1.e-14, rtol=0.)
            self.assertLessEqual(np.abs(control).max(), 1.)

            tangent = np.array([-row[1], row[0]])
            ends = np.sort(np.stack(((-1.-control)/tangent, (1.-control)/tangent)), axis=0)
            low, high = max(ends[0]), min(ends[1])
            if low <= high:
                competitors = control+np.linspace(low, high, 33)[:, None]*tangent
                self.assertLessEqual(control@control, float((competitors**2).sum(1).min())+1.e-14)
            np.testing.assert_array_equal(projection.choose(row[::-1], gap), control[::-1])
            np.testing.assert_array_equal(projection.choose(-row, gap), -control)

    def test_subnormal_and_large_coefficients(self):
        tiny = np.nextafter(0., 1.)
        huge = np.finfo(float).max
        np.testing.assert_array_equal(projection.choose([tiny, -tiny], tiny), [.5, -.5])
        np.testing.assert_array_equal(projection.choose([huge, -huge], huge), [.5, -.5])
        np.testing.assert_array_equal(projection.choose([tiny, huge], huge), [0., 1.])

    def test_strictly_real_and_finite_inputs(self):
        invalid = (
            ([1.], 0.),
            ([[1., 2.]], 0.),
            ([1., 2., 3.], 0.),
            ([1., np.nan], 0.),
            ([np.inf, 1.], 0.),
            ([1.+0.j, 2.], 0.),
            ([True, 2.], 0.),
            (['1', 2.], 0.),
            ([1., 2.], [0.]),
            ([1., 2.], np.bool_(False)),
            ([1., 2.], np.inf),
            ([1., 2.], 0.j),
            ([0., 0.], np.nan),
        )
        for row, target in invalid:
            with self.subTest(row=row, target=target), self.assertRaises(ValueError):
                projection.choose(row, target)


if __name__ == '__main__':
    unittest.main()
