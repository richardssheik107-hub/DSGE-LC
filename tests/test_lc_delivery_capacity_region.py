"""Exact certificates and independent LP checks for #509 joint support."""

from fractions import Fraction
from itertools import combinations
import unittest

import numpy as np

from scripts.lc_evidence import delivery_capacity_region as capacity


def lp_vertex_distance(points, box):
    """Enumerate basic feasible vertices of the tiny distance LP.

    Variables are one nonnegative weight per input row plus the common
    relaxation t. This oracle works in weight space and does not use hulls.
    """
    n = len(points)
    weights_sum = np.r_[np.ones(n), 0.]
    gross = np.vstack([np.column_stack([points.T, -np.ones(2)]),
                       np.column_stack([-points.T, -np.ones(2)])])
    upper = np.r_[np.zeros(n + 1), box[:, 1], -box[:, 0]]
    inequalities = np.vstack([-np.eye(n + 1), gross])
    best = np.inf
    for active in combinations(range(len(inequalities)), n):
        active = list(active)
        matrix = np.vstack([weights_sum, inequalities[active]])
        try:
            x = np.linalg.solve(matrix, np.r_[1., upper[active]])
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(x).all() and np.all(inequalities @ x <= upper + 2.e-11):
            best = min(best, x[-1])
    if not np.isfinite(best):
        raise AssertionError('No feasible vertex of the independent LP')
    return max(0., best)


class DeliveryCapacityRegion(unittest.TestCase):
    def check_certificate(self, points, box, record):
        exact = [[Fraction(float(x)) for x in point] for point in points]
        bounds = [[Fraction(float(x)) for x in axis] for axis in box]
        if record['status'] == 'compatible':
            self.assertIsNone(record['separator'])
            about = record['witness']
            indices = about['indices']
            weights = list(map(Fraction, about['weights_exact']))
            self.assertEqual(len(indices), len(weights))
            self.assertLessEqual(len(indices), 3)
            self.assertEqual(sum(weights), 1)
            self.assertGreater(min(weights), 0)
            self.assertEqual(len(set(indices)), len(indices))
            result = [sum(w * exact[i][j] for i, w in zip(indices, weights, strict=True)) for j in range(2)]
            self.assertEqual(result, list(map(Fraction, about['point_exact'])))
            for x, (lo, hi) in zip(result, bounds, strict=True):
                self.assertLessEqual(lo, x)
                self.assertLessEqual(x, hi)
        else:
            self.assertIsNone(record['witness'])
            separator = record['separator']
            n = list(map(Fraction, separator['normal_exact']))
            self.assertEqual(sum(abs(x) for x in n), 1)
            model_min = min(sum(x * y for x, y in zip(n, point, strict=True)) for point in exact)
            observed_max = sum(w * (hi if w >= 0 else lo)
                               for w, (lo, hi) in zip(n, bounds, strict=True))
            self.assertEqual(model_min, Fraction(separator['model_min_exact']))
            self.assertEqual(observed_max, Fraction(separator['observed_max_exact']))
            self.assertEqual(Fraction(record['gap_exact']), model_min - observed_max)
            self.assertGreater(model_min, observed_max)

    def analyze(self, points, q, c, **kwargs):
        points = np.asarray(points)
        answer = capacity.analyze(points, q, c, **kwargs)
        self.check_certificate(points, (q, c), answer['hull'])
        return answer

    def test_all_three_projections_can_pass_while_joint_box_is_separated(self):
        answer = self.analyze([[0., 0.], [2., 4.]], [1., 1.], [3., 3.])
        self.assertTrue(all(row['status'] == 'compatible' for row in answer['projections'].values()))
        self.assertEqual(answer['projections']['v']['observed'], [-2., -2.])
        self.assertEqual(answer['hull']['status'], 'separated')
        self.assertEqual(Fraction(answer['hull']['gap_exact']), Fraction(1, 3))
        self.assertEqual(answer['uniform']['status'], 'separated')

    def test_edge_intersection_without_any_branch_or_mean_in_box(self):
        answer = self.analyze([[0., 2.], [2., 0.], [4., 4.]], [.9, 1.1], [.9, 1.1])
        self.assertEqual(answer['hull']['status'], 'compatible')
        self.assertEqual(set(answer['hull']['witness']['indices']), {0, 1})
        self.assertEqual(answer['branches']['counts'], dict(compatible=0, uncertain=0, separated=3))
        self.assertEqual(answer['uniform']['status'], 'separated')

    def test_box_inside_triangle_uses_three_original_branch_weights(self):
        answer = self.analyze([[0, 0], [4, 0], [0, 4]], [.5, .5], [.5, .5])
        self.assertEqual(answer['hull']['witness']['weights_exact'], ['3/4', '1/8', '1/8'])
        self.assertEqual(answer['hull']['witness']['point'], [.5, .5])

    def test_duplicate_branches_keep_probability_mass_and_collinear_hull_degenerates(self):
        answer = self.analyze([[0, 0], [0, 0], [3, 3]], [1, 1], [1, 1])
        self.assertEqual(answer['hull']['vertices'], [0, 2])
        self.assertEqual(answer['uniform']['point_exact'], ['1', '1'])
        self.assertEqual(answer['uniform']['status'], 'compatible')
        self.assertEqual(answer['branches']['status'], 'separated')
        point = self.analyze([[4, 7], [4, 7]], [4, 4], [7, 7])
        self.assertEqual(point['hull']['witness']['indices'], [0])
        self.assertEqual(point['branches']['counts']['compatible'], 2)

    def test_touch_and_small_strict_separation_have_distinct_certificates(self):
        points = [[0., 0.], [2., 2.]]
        touch = self.analyze(points, [2., 3.], [1.9, 2.])
        self.assertEqual(touch['hull']['status'], 'compatible')
        near = self.analyze(points, [2. + 1.e-9, 3.], [1.9, 2.])
        self.assertEqual(near['hull']['status'], 'uncertain')
        self.assertEqual(near['branches']['counts']['uncertain'], 1)
        far = self.analyze(points, [2. + 2.e-8, 3.], [1.9, 2.])
        self.assertEqual(far['hull']['status'], 'separated')
        zero_tolerance = self.analyze(points, [2. + 1.e-9, 3.], [1.9, 2.], tolerance=0.)
        self.assertEqual(zero_tolerance['hull']['status'], 'separated')

    def test_robust_geometry_when_float_orientation_underflows(self):
        small = 1.e-180
        points = [[0., 0.], [small, 0.], [0., small]]
        answer = self.analyze(points, [small / 3, small / 3], [small / 3, small / 3])
        self.assertEqual(answer['hull']['status'], 'compatible')
        self.assertEqual(len(answer['hull']['vertices']), 3)
        self.assertEqual(len(answer['hull']['witness']['indices']), 3)

    def test_finite_input_can_exceed_binary_float_range_in_derived_projection(self):
        large = np.finfo(float).max
        answer = self.analyze([[large, -large]], [-large, -large], [large, large])
        self.assertEqual(answer['hull']['status'], 'separated')
        self.assertIsNone(answer['hull']['gap'])
        self.assertEqual(Fraction(answer['hull']['gap_exact']), 2 * Fraction(large))
        self.assertIsNone(answer['projections']['v']['model'][0])

    def test_invalid_array_interval_and_tolerance_are_rejected(self):
        for data in ([], [1., 2.], [[1.]], [[1., np.inf]], [[1., np.nan]]):
            with self.subTest(data=data), self.assertRaises(ValueError):
                capacity.analyze(data, [0., 1.], [0., 1.])
        for q in ([1., 0.], [1.], [0., np.inf]):
            with self.subTest(q=q), self.assertRaises(ValueError):
                capacity.analyze([[1., 1.]], q, [0., 1.])
        for tolerance in (-1., np.inf, np.nan):
            with self.subTest(tolerance=tolerance), self.assertRaises(ValueError):
                capacity.analyze([[1., 1.]], [0., 1.], [0., 1.], tolerance=tolerance)

    def test_gap_matches_independent_linear_program_on_small_generic_and_degenerate_sets(self):
        rng = np.random.default_rng(509)
        for n in range(1, 6):
            for case in range(8):
                points = rng.integers(-12, 12, (n, 2)) / 4
                box = np.sort(rng.integers(-12, 12, (2, 2)) / 4, axis=1)
                if case % 4 == 0:
                    points[:, 1] = 2 * points[:, 0] + 1
                if case % 4 == 1:
                    box[0, 1] = box[0, 0]
                if case % 4 == 2:
                    points[-1] = points[0]
                with self.subTest(n=n, case=case):
                    answer = self.analyze(points, *box)
                    distance = lp_vertex_distance(points, box)
                    self.assertAlmostEqual(answer['hull']['gap'], distance, places=10)
                    self.assertEqual(answer['hull']['status'] == 'compatible', distance < 1.e-10)


if __name__ == '__main__':
    unittest.main()
