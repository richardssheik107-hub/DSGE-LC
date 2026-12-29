import json
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_commit_distance as distance
from tests.lc_live_highs import setUpModule  # noqa: F401


def absolute_problem(targets, constant):
    n = len(targets)
    rows = np.zeros((2*n, n+2))
    j = np.arange(n)
    rows[j, 0] = 1.0
    rows[j+n, 0] = -1.0
    rows[j, j+1] = rows[j+n, j+1] = -1.0
    rows[:n, -1], rows[n:, -1] = -targets, targets
    return rows, np.r_[0.0, np.ones(n), constant]


class CommitDistanceTests(unittest.TestCase):
    def certify(self, rows, objective, edition, expected):
        value, w, y, stats = distance.minimum(rows, objective, edition)
        self.assertAlmostEqual(value, expected)
        self.assertEqual(value, objective @ w)
        self.assertEqual(w.shape, objective.shape)
        self.assertEqual(w[-1], 1.0)
        self.assertEqual(y.shape, (len(rows),))
        self.assertTrue((y >= 0.0).all())
        self.assertLessEqual(np.max(rows @ w, initial=0.0), distance.TOL)
        np.testing.assert_allclose(rows[:, :-1].T @ y + objective[:-1], 0.0,
                                   atol=distance.TOL, rtol=0.0)
        self.assertEqual(stats["lower_bound"], rows[:, -1] @ y + objective[-1])
        self.assertLessEqual(abs(value - stats["lower_bound"]), distance.TOL)
        self.assertLessEqual(max(stats[k] for k in ("violation", "stationarity", "gap")),
                             distance.TOL)
        json.dumps(stats, allow_nan=False)
        return w

    def test_56_absolute_changes_and_a_negative_primal_optimum(self):
        targets = np.r_[np.full(50, -3.0), np.full(6, 2.0)]
        rows, objective = absolute_problem(targets, 2.0)
        for edition in ("A", "B"):
            with self.subTest(edition=edition):
                w = self.certify(rows, objective, edition, 32.0)
                self.assertAlmostEqual(w[0], -3.0)
                np.testing.assert_allclose(w[1:-1], np.abs(w[0]-targets),
                                           atol=distance.TOL, rtol=0.0)

    def test_degenerate_optimal_face_and_dual_independence(self):
        targets = np.arange(-28.0, 28.0)
        rows, objective = absolute_problem(targets, 2.0)
        # Duplicate a row and add a free coordinate so a dual or primal
        # optimum need not be unique.
        rows = np.insert(np.vstack((rows, rows[0])), -1, 0.0, axis=1)
        objective = np.insert(objective, -1, 0.0)
        a = self.certify(rows, objective, "A", 786.0)
        with patch.object(distance, "_solve_a", side_effect=AssertionError("separate B LP")):
            b = self.certify(rows, objective, "B", 786.0)
        self.assertTrue(-1.0 <= a[0] <= 0.0 and -1.0 <= b[0] <= 0.0)

    def test_invalid_reconstructed_b_witness_fails_without_fallback(self):
        rows, objective = np.array([[1.0, 0.0], [-1.0, -1.0]]), np.array([1.0, 0.0])
        with patch.object(distance, "_solve_b", return_value=(np.array([-1.1]), np.array([0.0, 1.0]))):
            with self.assertRaisesRegex(distance.AcceptanceError, "certificate exceeds tolerance"):
                distance.minimum(rows, objective, "B")

    def test_infeasible_and_unbounded_problems_have_no_optimum_certificate(self):
        objective = np.array([-1.0, 0.0])
        infeasible = np.array([[1.0, 1.0], [-1.0, 1.0]])
        unbounded = np.array([[-1.0, 0.0]])
        for edition in ("A", "B"):
            for rows in (infeasible, unbounded):
                with self.subTest(edition=edition), self.assertRaises(distance.AcceptanceError):
                    distance.minimum(rows, objective, edition)

    def test_constant_and_empty_constraints(self):
        for edition in ("A", "B"):
            self.certify(np.array([[-1.0], [0.0]]), np.array([2.0]), edition, 2.0)
            self.certify(np.empty((0, 2)), np.array([0.0, 2.0]), edition, 2.0)
            with self.assertRaises(distance.AcceptanceError):
                distance.minimum(np.array([[0.1]]), np.array([2.0]), edition)
            with self.assertRaises(distance.AcceptanceError):
                distance.minimum(np.empty((0, 2)), np.array([1.0, 2.0]), edition)

    def test_invalid_objective_and_edition(self):
        rows = np.array([[1.0, 0.0]])
        for objective, edition in ((np.array([1.0]), "A"), (np.array([np.nan, 0.0]), "A"),
                                   (np.array([1.0, 0.0]), "other")):
            with self.assertRaises(ValueError):
                distance.minimum(rows, objective, edition)
