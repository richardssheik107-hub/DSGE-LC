import json
import unittest
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence.dispatch_distance import distance


class DispatchDistanceTests(unittest.TestCase):
    def certificates(self, points, target, expected):
        answer = distance(points, target)
        json.dumps(answer, allow_nan=False)
        rows = [list(map(Fraction, row)) for row in np.asarray(points, dtype=float).tolist()]
        y = list(map(Fraction, np.asarray(target, dtype=float).tolist()))
        w = list(map(Fraction, answer["weights"]))
        v = list(map(Fraction, answer["direction"]))
        self.assertEqual(len(w), len(rows))
        self.assertGreater(sum(w), 0)
        self.assertTrue(all(p >= 0 for p in w))
        self.assertLessEqual(sum(map(abs, v)), 1)
        mixture = [sum(weight * z for weight, z in zip(w, column)) / sum(w)
                   for column in zip(*rows)]
        upper = max(abs(a - b) for a, b in zip(y, mixture))
        lower = max(0, sum(a * b for a, b in zip(v, y)) -
                    max(sum(a * b for a, b in zip(v, row)) for row in rows))
        self.assertLessEqual(Fraction(answer["lower"]), lower)
        self.assertGreaterEqual(Fraction(answer["upper"]), upper)
        self.assertEqual(answer["point"], list(map(float, mixture)))
        self.assertEqual(answer["nearest"], float(upper))
        self.assertEqual(answer["norm"], float(max(map(abs, y))))
        self.assertLessEqual(Fraction(answer["lower"]), expected)
        self.assertGreaterEqual(Fraction(answer["upper"]), expected)
        return answer

    def test_coordinate_ranges_can_cover_without_shared_weights(self):
        points = [[0, 2], [2, 0]]
        target = [0, 0]
        answer = self.certificates(points, target, 1)
        self.assertEqual((answer["lower"], answer["upper"]), (1.0, 1.0))
        self.assertEqual(answer["weights"], [0.5, 0.5])

    def test_exact_interior_and_degenerate_duplicates(self):
        interior = self.certificates([[0], [2], [2]], [1], 0)
        self.assertEqual(interior["upper"], 0.0)
        repeated = self.certificates([[1, 2], [1, 2]], [2, 5], 3)
        self.assertEqual((repeated["lower"], repeated["upper"]), (3.0, 3.0))
        self.assertEqual(repeated["direction"], [0.0, 1.0])

    def test_512_points_with_mixed_coordinate_scales_and_duplicates(self):
        offsets = np.linspace(-1.0, 1.0, 256)
        rows = np.column_stack((2.0 ** 30 + offsets, 1.0e-6 * offsets, 2.0 - offsets,
                                4.0 + offsets))
        points = np.repeat(rows, 2, axis=0)
        target = [2.0 ** 30, 0.0, 2.5, 4.5]
        answer = self.certificates(points, target, Fraction(1, 2))
        self.assertLess(answer["upper"] - answer["lower"], 1e-13)

    def test_uniformly_tiny_joint_gap_stays_positive(self):
        scale = 2.0 ** -500
        answer = self.certificates([[0.0, 2 * scale], [2 * scale, 0.0]], [0.0, 0.0],
                                   Fraction(scale))
        self.assertEqual((answer["lower"], answer["upper"]), (scale, scale))

    def test_cancellation_cannot_turn_a_tiny_certified_upper_into_zero(self):
        a = 2.0 ** 50
        points = [[a], [a + 1.0]]
        fake = SimpleNamespace(success=True, x=np.array([0.25, 0.75, 0.0]),
                               ineqlin=SimpleNamespace(marginals=[0.0, 0.0]))
        with patch("scripts.lc_evidence.dispatch_distance.linprog", return_value=fake):
            answer = self.certificates(points, [a + 0.5], 0)
        self.assertEqual(answer["upper"], 0.25)

    def test_solver_success_with_no_weight_witness_is_an_error(self):
        fake = SimpleNamespace(success=True, x=np.array([-1e-11, 0.0, 0.0]))
        with patch("scripts.lc_evidence.dispatch_distance.linprog", return_value=fake):
            with self.assertRaisesRegex(RuntimeError, "empty weight witness"):
                distance([[0], [1]], [0.5])

    def test_scheduler_fallback_keeps_parallel_simplex_disabled(self):
        fail = SimpleNamespace(success=False, status=4)
        witness = SimpleNamespace(success=True, x=np.array([0.5, 0.5, 0.0]),
                                  ineqlin=SimpleNamespace(marginals=[0.0, 0.0]))
        with patch("scripts.lc_evidence.dispatch_distance.linprog", side_effect=[fail, witness]) as lp:
            self.assertEqual(distance([[0], [1]], [0.5])["upper"], 0.0)
        first, second = [entry.kwargs for entry in lp.call_args_list]
        self.assertEqual(first["options"]["threads"], 1)
        self.assertNotIn("threads", second["options"])
        self.assertEqual(second["method"], "highs-ds")
        self.assertIs(second["options"]["parallel"], False)

    def test_input_validation(self):
        for points, target in (([], [1]), ([[0] * 5], [0] * 5), ([[0]], [[1]]),
                               ([[0]], [np.inf]), ([[np.nan]], [0]), ([[1 + 2j]], [0])):
            with self.subTest(points=points, target=target), self.assertRaises(ValueError):
                distance(points, target)
