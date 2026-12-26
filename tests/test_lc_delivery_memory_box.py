"""Synthetic exact and floating cross-checks for the #557 tangent box."""
from fractions import Fraction
import json
import math
import unittest

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import delivery_memory_box as m


class MemoryBoxTest(unittest.TestCase):
    def test_unitization_interiors_and_ray_boundary(self):
        j = [[4., 0.], [0., 2.]]
        r = m.inspect(j, [1., -.5], [.5, 2.])
        self.assertEqual(r['unit_jacobian'], [[2., 0.], [0., 4.]])
        self.assertEqual(r['singular_values'], [4., 2.])
        self.assertEqual((r['rank'], r['exact_rank'], r['condition_number']), (2, 2, 2.))
        self.assertEqual(r['intervals'], [[-2., 2.], [-4., 4.]])
        self.assertEqual(r['nearest']['control'], [.25, -.25])
        self.assertEqual(r['nearest']['distance_bounds'], [0., 0.])
        self.assertEqual(r['ray']['max_scale'], 2.)
        self.assertEqual(r['ray']['control'], [.5, -.5])
        self.assertTrue(r['exact_box'])
        self.assertIsNone(r['separation'])
        boundary = m.inspect(j, [2., 4.], [.5, 2.])
        self.assertTrue(boundary['exact_box'])
        self.assertEqual(boundary['ray']['max_scale'], 1.)

    def test_marginal_projections_do_not_imply_joint_reach(self):
        j = [[1., 1.], [1., -1.]]
        result = m.inspect(j, [1.5, 1.5], [1., 1.])
        self.assertTrue(all(a <= 1.5 <= b for a, b in result['intervals']))
        self.assertFalse(result['exact_box'])
        self.assertEqual(result['status'], 'separated')
        self.assertEqual(result['ray']['scale_exact'], [2, 3])
        self.assertEqual(result['ray']['control'], [1., 0.])
        self.assertEqual(result['nearest']['control'], [1., 0.])
        self.assertEqual(result['nearest']['achieved'], [1., 1.])
        cert = result['separation']
        self.assertEqual(cert['normal'], [1., 1.])
        self.assertEqual(cert['support_value'], 2.)
        self.assertEqual(cert['margin_exact'], [1, 1])
        self.assertAlmostEqual(result['nearest']['distance'], math.sqrt(.5))

    def test_project_to_an_oblique_edge_and_verify_original_box(self):
        j = np.array([[3., 2.], [1., -2.]])
        b = np.array([2., .5])
        q = np.array([9., .75])
        r = m.inspect(j, q, b)
        p = np.array(r['nearest']['control'])
        residual = q-j@p
        self.assertEqual(p.tolist(), [2., .5])
        self.assertAlmostEqual(r['nearest']['distance'], np.linalg.norm(residual))
        n = np.array(r['separation']['normal'])
        h = abs(n@j)@b
        self.assertAlmostEqual(h, r['separation']['support_value'])
        self.assertGreater(n@q, h)
        self.assertAlmostEqual(n@q-h, r['separation']['margin'])
        self.assertAlmostEqual(np.linalg.norm(residual), (n@q-h)/np.linalg.norm(n))
        self.assertEqual(r['ray']['scale_exact'], [16, 27])

        # Nearest to the middle of an edge with the other control unsaturated.
        j = [[1, 1], [1, -1]]
        r = m.inspect(j, [2., .5], [1., 1.])
        self.assertEqual(r['nearest']['control'], [1., .75])
        self.assertEqual(r['nearest']['achieved'], [1.75, .25])

    def test_rank_one_off_span_and_near_singular_box(self):
        j = [[1., 2.], [2., 4.]]
        along = m.inspect(j, [2.75, 5.5], [1., 1.])
        self.assertEqual((along['rank'], along['exact_rank']), (1, 1))
        self.assertIsNone(along['condition_number'])
        self.assertTrue(along['exact_box'])
        self.assertEqual(along['nearest']['control'], [.75, 1.])
        self.assertEqual(along['ray']['scale_exact'], [12, 11])
        off = m.inspect(j, [3., 0.], [1., 1.])
        self.assertEqual(off['ray']['max_scale'], 0.)
        self.assertEqual(off['nearest']['control'], [.12, .24])
        self.assertEqual(off['separation']['support_value'], 0.)
        self.assertFalse(off['exact_box'])
        nearly = [[1., 1.], [1., 1. + 1.e-12]]
        r = m.inspect(nearly, [2., 2. + 1.e-12], [1., 1.])
        self.assertEqual((r['rank'], r['exact_rank']), (1, 2))
        self.assertGreater(r['condition_number'], 1.e12)
        self.assertTrue(r['exact_box'])

    def test_rank_zero_zero_gap_and_gray_band(self):
        origin = m.inspect([[0, 0], [0, 0]], [0, 0], [1, 2])
        self.assertEqual((origin['rank'], origin['exact_rank']), (0, 0))
        self.assertTrue(origin['exact_box'])
        self.assertEqual(origin['nearest']['control'], [0., 0.])
        self.assertEqual(origin['ray']['status'], 'unbounded')
        point = m.inspect([[0, 0], [0, 0]], [3, 4], [1, 2])
        self.assertFalse(point['exact_box'])
        self.assertEqual(point['nearest']['distance'], 5.)
        self.assertEqual(point['separation']['normal_exact'], [[3, 4], [1, 1]])
        j = [[1, 0], [0, 1]]
        gray = m.inspect(j, [Fraction(1)+Fraction(m.TOLERANCE), 0], [1, 1])
        self.assertFalse(gray['exact_box'])
        self.assertTrue(gray['within_tolerance'])
        self.assertEqual(gray['status'], 'gray')
        self.assertTrue(gray['separation']['verified'])
        outside = m.inspect(j, [1.+2.e-8, 0], [1, 1])
        self.assertFalse(outside['within_tolerance'])
        self.assertEqual(outside['status'], 'separated')

    def test_analytic_reverse_certificate_over_random_synthetic_boxes(self):
        rng = np.random.default_rng(2755)
        grid = np.array([(i/8, j/8) for i in range(-8, 9) for j in range(-8, 9)])
        for _ in range(40):
            j = rng.integers(-4, 5, (2, 2))
            b = rng.uniform(.2, 3., 2)
            q = rng.normal(0., 4., 2)
            r = m.inspect(j, q, b)
            p = np.array(r['nearest']['control'])
            residual = q-j@p
            self.assertTrue(np.all(abs(p) <= b))
            d = np.linalg.norm(residual)
            self.assertAlmostEqual(d, r['nearest']['distance'])
            candidates = (grid*b)@j.T
            self.assertLessEqual(d-1.e-12, np.min(np.linalg.norm(candidates-q, axis=1)))
            full = j*b
            if np.linalg.det(j):
                value = np.linalg.solve(full, q)
                self.assertAlmostEqual(r['ray']['max_scale'], 1/max(abs(value)))
                assert_allclose(r['singular_values'], np.linalg.svd(full, compute_uv=False), rtol=1.e-12)
            if r['exact_box']:
                continue
            cert = r['separation']
            col1 = [Fraction(int(j[0, 0])), Fraction(int(j[1, 0]))]
            col2 = [Fraction(int(j[0, 1])), Fraction(int(j[1, 1]))]
            normal = [Fraction(*cert['normal_exact'][i]) for i in (0, 1)]
            offset = sum(abs(sum(a*c for a, c in zip(normal, col)))*Fraction(radius)
                         for col, radius in zip((col1, col2), b))
            margin = sum(a*Fraction(v) for a, v in zip(normal, q))-offset
            self.assertGreater(margin, 0)
            self.assertEqual(Fraction(*cert['margin_exact']), margin)

    def test_extreme_sizes_and_invalid_inputs_still_json_ready(self):
        huge = m.inspect([[1.e308, 0], [0, 0]], [1.e-300, 0], [1.e308, 1])
        self.assertTrue(huge['exact_box'])
        self.assertEqual(huge['ray']['status'], 'bounded')
        self.assertIsNone(huge['ray']['max_scale'])
        self.assertGreater(Fraction(*huge['ray']['scale_exact']), 1)
        tiny = m.inspect([[1.e-300, 0], [0, 1.e-300]], [1.e-300, 0], [1.e-300, 1.e-300])
        self.assertEqual(tiny['rank'], 0)
        self.assertEqual(tiny['exact_rank'], 2)
        self.assertEqual(tiny['nearest']['distance'], 1.e-300)
        self.assertGreater(Fraction(*tiny['separation']['margin_exact']), 0)
        for value in (huge, tiny):
            self.assertEqual(json.loads(json.dumps(value, allow_nan=False)), value)
        with self.assertRaises(ValueError):
            m.inspect([[1, 0], [0, 1]], [1, 0], [1, 0])
        with self.assertRaises(ValueError):
            m.inspect([[1, 0], [0, 1]], [math.inf, 0], [1, 1])
