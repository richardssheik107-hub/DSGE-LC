"""A numerical proposal cannot inherit the label of an equilibrium solution."""
import unittest
from types import SimpleNamespace

import numpy as np

from scripts.lc_evidence import dispatch_feasible_release as step, live_limit_check


class FeasibleTrial(unittest.TestCase):
    def test_different_faces_against_bisection(self):
        rng = np.random.default_rng(719)
        u = rng.standard_normal((1024, 32))
        h = np.column_stack((u[:, 24:26], -u[:, 24:26].sum(1)))
        orig = u.copy()
        n = step.bounded(u, 24, .092)
        target, _ = live_limit_check.projection(h, .092)
        self.assertEqual(n, int((abs(h).max(1) > .092+1.e-8).sum()))
        np.testing.assert_allclose(target[:, :2], u[:, 24:26], rtol=0., atol=1.e-12)
        np.testing.assert_array_equal(u[:, :24], orig[:, :24])
        np.testing.assert_array_equal(u[:, 26:], orig[:, 26:])

    def test_third_only_and_boundary(self):
        u = np.array([[.7, .7], [1., -1.], [0., .2]])
        self.assertEqual(step.bounded(u, 0, 1.), 1)
        np.testing.assert_allclose(u, [[.5, .5], [1., -1.], [0., .2]], atol=1.e-14)
        self.assertEqual(step.bounded(u, 0, 1.), 0)

    def test_feedback_before_transition_and_no_terminal_edit(self):
        t = SimpleNamespace(m=SimpleNamespace(npositive=0), volume=1., ns=1)
        t.allocation = lambda x, u: {'h': np.c_[u, -u.sum(1)]}
        t.move = lambda x, z: z['h'][:, :1]
        x = [np.zeros((1, 1)) for _ in range(7)]
        v = [np.zeros((1, 2)) for _ in range(7)]
        update = [(np.array([[2., 0.]]), np.array([[[1.], [0.]]])) for _ in range(7)]
        states, choices, edits = step.trial(t, x, v, update, 1.)
        self.assertEqual(edits, [1]*6)
        np.testing.assert_array_equal(np.ravel(states), [0.]+[1.]*6)
        np.testing.assert_array_equal(choices[-1], [[3., 0.]])
        self.assertTrue(all(not np.any(y) for y in v))
