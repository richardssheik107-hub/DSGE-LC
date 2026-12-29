"""Synthetic certificate checks for both LP formulations."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_commit_solver as solver
from tests.lc_live_highs import setUpModule  # noqa: F401


class CommitSolver(unittest.TestCase):
    def check_witness(self, rows, edition, expected):
        feasible, witness, stats = solver.solve(rows, edition)
        self.assertIs(feasible, expected)
        self.assertEqual(witness.ndim, 1)
        self.assertTrue(np.isfinite(witness).all())
        json.dumps(stats, allow_nan=False)
        for field in ("violation", "phase_violation", "stationarity", "gap", "weight_error"):
            self.assertIsInstance(stats[field], float)
            self.assertLessEqual(stats[field], solver.TOL)
        if feasible:
            self.assertEqual(witness.shape, (rows.shape[1],))
            self.assertEqual(witness[-1], 1.0)
            self.assertLessEqual(np.max(rows @ witness, initial=0.0), solver.TOL)
        else:
            self.assertEqual(witness.shape, (rows.shape[0],))
            self.assertTrue(np.all(witness >= 0.0))
            self.assertLessEqual(abs(witness.sum() - 1.0), solver.TOL)
            self.assertLessEqual(np.max(abs(witness @ rows[:, :-1]), initial=0.0), solver.TOL)
            self.assertGreater(witness @ rows[:, -1], solver.TOL)
            self.assertAlmostEqual(stats["lower_bound"], witness @ rows[:, -1])
        return witness, stats

    def test_unrestricted_primal_coordinates(self):
        rows = np.array([[-1., 0., 2.], [1., 0., -3.], [0., -1., -5.],
                         [0., 1., 4.], [0., 0., 0.]])
        for edition in ("A", "B"):
            with self.subTest(edition=edition):
                self.check_witness(rows, edition, True)

    def test_independent_dual_and_redundant_row(self):
        rows = np.array([[1., 0., 0.], [0., 1., 0.], [-1., -1., 3.], [0., 0., -9.]])
        a, a_stats = self.check_witness(rows, "A", False)
        with patch.object(solver, "_solve_a", side_effect=AssertionError("B must solve its own LP")):
            b, b_stats = self.check_witness(rows, "B", False)
        np.testing.assert_allclose(a, [1 / 3, 1 / 3, 1 / 3, 0], atol=solver.TOL, rtol=0)
        np.testing.assert_allclose(b, a, atol=solver.TOL, rtol=0)
        self.assertAlmostEqual(a_stats["lower_bound"], b_stats["lower_bound"])

    def test_constant_only_near_threshold(self):
        for edition in ("A", "B"):
            for margin, expected in ((0.9e-9, True), (1e-9, True), (1.1e-9, False)):
                with self.subTest(edition=edition, margin=margin):
                    self.check_witness(np.array([[margin], [-2.0]]), edition, expected)

    def test_empty_and_rank_deficient_rows(self):
        for edition in ("A", "B"):
            with self.subTest(edition=edition):
                self.check_witness(np.empty((0, 3)), edition, True)
                self.check_witness(np.array([[0., 2., 7.], [0., 2., 7.]]), edition, True)

    def test_bad_inputs(self):
        cases = (np.array([1., 2.]), np.empty((1, 0)), np.array([[1, 2]]),
                 np.array([[1. + 1j, 0.]]), np.array([[1., np.nan]]), np.array([[np.inf]]))
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                solver.solve(rows, "A")
        with self.assertRaisesRegex(ValueError, "edition"):
            solver.solve(np.array([[0.]]), "a")

    def test_dense_synthetic_system(self):
        rng = np.random.default_rng(790)
        a = rng.standard_normal((340, 120))
        c = -(a @ rng.standard_normal(120)) - rng.uniform(.2, 1.0, len(a))
        rows = np.column_stack((a, c))
        extra = np.zeros((2, rows.shape[1]))
        extra[:, 0] = [1., -1.]
        extra[-1, -1] = 2
        for edition in ("A", "B"):
            with self.subTest(edition=edition):
                self.check_witness(rows, edition, True)
                self.check_witness(np.vstack((rows, extra)), edition, False)

    def test_gray_zone_kept_as_exception(self):
        rows = np.array([[1.05e-9]])
        # Numerically admissible slack program but neither submitted witness
        # crosses the original threshold in its required direction.
        result = (np.zeros(0), 1.05e-9, np.array([.9]), np.zeros(1), np.zeros(1))
        with patch.object(solver, "_solve_a", return_value=result):
            with self.assertRaisesRegex(solver.AcceptanceError, "unresolved"):
                solver.solve(rows, "A")

    def test_audit_rejects_broken_primal_dual_pair(self):
        rows = np.array([[1., 0.], [-1., 4.]])
        bad = {
            "stationarity": (np.array([2.]), 2., np.array([.4, .6]), np.zeros(1), np.zeros(1)),
            "nonfinite": (np.array([np.nan]), 2., np.array([.5, .5]), np.zeros(1), np.zeros(1)),
            "gap": (np.array([2.]), 3., np.array([.5, .5]), np.zeros(1), np.zeros(1)),
        }
        for name, result in bad.items():
            with self.subTest(name=name), patch.object(solver, "_solve_a", return_value=result):
                with self.assertRaises(solver.AcceptanceError):
                    solver.solve(rows, "A")

    def test_solver_failure_is_not_infeasibility(self):
        with patch.object(solver, "linprog", return_value=SimpleNamespace(success=False, status=2)):
            for edition in ("A", "B"):
                with self.subTest(edition=edition), self.assertRaisesRegex(
                    solver.AcceptanceError, "HiGHS failed"
                ):
                    solver.solve(np.array([[1., 0.]]), edition)


if __name__ == "__main__":
    unittest.main()
