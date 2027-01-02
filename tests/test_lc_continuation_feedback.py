"""Synthetic two-child direction, plus nonlinear and invalid inheritance."""

import unittest

import numpy as np

from scripts.lc_evidence.continuation_feedback import parent_direction, propagate


class TestFeedback(unittest.TestCase):
    def setUp(self):
        self.x = np.array([0.5, 0.7])
        self.u = np.array([[0.75], [1.25]])
        self.g = np.array([[-0.02], [0.03]])
        self.h = np.array([[[0.4]], [[0.6]]])

    def test_linear_system(self):
        def advance(v):
            return np.stack([v[:, 0:1], v[:, 1:2]], axis=1)

        def eq(v, x, w):
            return v + w[:, :, 0] - 1.0

        d, A, b = parent_direction(self.x, self.u, self.g, self.h, advance, eq)
        np.testing.assert_allclose(A, np.diag([1.4, 1.6]))
        np.testing.assert_allclose(b, self.x + (self.u + self.g)[:, 0] - 1.0)
        zero = advance(self.x[None])[0]
        first = advance((self.x + d)[None])[0]
        w = propagate(self.u, self.g, self.h, zero, first, 1.0)
        np.testing.assert_allclose(
            eq((self.x + d)[None], first[None], w[None]), 0.0, atol=1e-12
        )

    def test_scale_affine_only(self):
        old = self.x[:, None]
        new = old**2
        neww = propagate(self.u, self.g, self.h, old, new, 0.5)
        np.testing.assert_allclose(
            neww, self.u + 0.5 * self.g + self.h[:, :, 0] * (new - old)
        )

    def test_reject_shape(self):
        with self.assertRaises(ValueError):
            propagate(self.u, self.g, self.h, self.u, self.u[:1], 1.0)

    def test_no_bad_direction(self):
        with self.assertRaises(ValueError):
            parent_direction(
                self.x,
                self.u,
                self.g,
                self.h,
                lambda v: v.real[:, :, None],
                lambda v, x, w: v,
            )
