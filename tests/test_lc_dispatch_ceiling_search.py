"""Synthetic ceiling tests with independent objective evaluations."""
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_ceiling_search as ceiling


def coordinates(s, d):
    return [(s+d)/2., (s-d)/2.]


def objective(vertices, center, controls):
    total = 0.
    for month, control in zip(vertices, controls, strict=True):
        total += max(((g+b)-center)**2-2.*control*(g-b)+control**2 for g, b in month)
    return total/len(vertices)


def midpoint(vertices):
    s = vertices[:, :, 0]+vertices[:, :, 1]
    d = vertices[:, :, 0]-vertices[:, :, 1]
    centers = (s.min(1)+s.max(1))/2.
    levels = (d.min(1)+d.max(1))/2.
    return centers.mean(), levels-levels.mean()


class CeilingSearchTests(unittest.TestCase):
    def test_repeated_vertices_and_single_month(self):
        vertices = np.array([[coordinates(s, d)]*4 for s, d in ((1., -2.), (3., 4.), (5., 1.))])
        c, z = ceiling.search(vertices)
        self.assertEqual(c, 3.)
        np.testing.assert_array_equal(z, [-3., 3., 0.])
        one_month = np.array([[coordinates(s, d) for s, d in product((2., 6.), (-1., 3.))]])
        c, z = ceiling.search(one_month)
        self.assertEqual(c, 4.)
        np.testing.assert_array_equal(z, [0.])

    def test_joint_minimum_improves_on_monthly_midpoints(self):
        vertices = np.array([[coordinates(s, d) for s, d in product((-1., 1.), (i, i+4))]
                             for i in (0, 2)])
        c, z = ceiling.search(vertices)
        self.assertAlmostEqual(c, 0., places=7)
        np.testing.assert_allclose(z, [0., 0.], rtol=0., atol=1.e-7)
        self.assertAlmostEqual(objective(vertices, c, z), 1., places=7)
        self.assertGreater(objective(vertices, *midpoint(vertices)), 3.)

    def test_sixteen_vertices_deterministic_at_different_units(self):
        rng = np.random.default_rng(697)
        signs = np.array(list(product((-1., 1.), repeat=4)))
        base = rng.normal(size=(7, 1, 2))
        moves = rng.normal(size=(7, 4, 2))
        vertices = base+np.sum(signs[None, :, :, None]*moves[:, None, :, :], axis=2)
        center, control = ceiling.search(vertices)
        self.assertIs(type(center), float)
        self.assertEqual(control.shape, (7,))
        self.assertAlmostEqual(float(control.mean()), 0., places=14)
        self.assertLessEqual(objective(vertices, center, control), objective(vertices, *midpoint(vertices)))
        again, again_control = ceiling.search(vertices)
        self.assertEqual(center, again)
        np.testing.assert_array_equal(control, again_control)
        for scale in (2.**-300, 2.**300):
            scaled_center, scaled_control = ceiling.search(scale*vertices)
            self.assertEqual(center, scaled_center/scale)
            np.testing.assert_array_equal(control, scaled_control/scale)

    def test_bad_float_candidate_and_invalid_vertices(self):
        vertices = np.array([[coordinates(s, d) for s, d in product((-2., 4.), (i, i+2))]
                             for i in (0, 2)])
        c0, z0 = midpoint(vertices)
        for candidate in (np.array([1.e6, .1, -.1]), np.array([np.nan, 1., 2.])):
            with self.subTest(candidate=candidate), patch.object(ceiling, '_fit', return_value=candidate):
                c, z = ceiling.search(vertices)
            self.assertEqual(c, c0)
            np.testing.assert_array_equal(z, z0)
        for bad in (vertices[0], vertices[:, :-1], vertices[:0], vertices.astype(complex),
                    vertices.astype(str), np.full_like(vertices, np.inf)):
            with self.subTest(shape=bad.shape, dtype=bad.dtype), self.assertRaises(ValueError):
                ceiling.search(bad)


if __name__ == '__main__':
    unittest.main()
