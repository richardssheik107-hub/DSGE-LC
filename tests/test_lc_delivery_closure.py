"""Synthetic checks of the predecessor planning and portfolio closure."""
import contextlib
import io
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_closure as closure


FIELDS = [0, 4, 8, 9, 10]


def model(gamma):
    anchor = np.ones(24)
    anchor[FIELDS] = [3., 10., 2., 4., 8.]
    return SimpleNamespace(
        c0=SimpleNamespace(spot=10., q=3.),
        p=SimpleNamespace(gamma=(4., *gamma), shock_scales=[0., 0., 0., .125]),
        positive_anchor=anchor,
    )


def controls(m, levels):
    u = np.zeros((len(levels), 32))
    u[:, FIELDS] = np.log(np.asarray(levels) / m.positive_anchor[FIELDS])
    return u


class ToyTree:
    """Two-layer conditional affine system in log controls."""

    ns = 27
    ix = 0
    mode = 'near'
    origin = 'synthetic'
    volume = 1.
    unit = 2.
    shared = np.array([1., 0., 13., 5.2])

    def __init__(self):
        self.m = model((1., 1., 1.))
        self.m.successors = self.successors
        self.base = controls(self.m, [[2., 8., 4., 1., 1.], [6., 18., 1., 1., 4.]])
        self.center = np.zeros(self.ns)
        self.center[14:18] = self.shared
        self.center[3] = self.m.p.shock_scales[3]
        self.slopes = np.zeros((32, self.ns))
        self.slopes[0, 17] = .08
        self.slopes[4, 16] = .03
        self.slopes[2, 0] = .21

    def target(self, x):
        return self.base[(x[:, 1] > 0.).astype(int)] + (x - self.center) @ self.slopes.T

    def allocation(self, x, u):
        return u

    def successors(self, x, u):
        y = np.repeat(x[:, None, :], 16, axis=1)
        y[:, :, 0] = (.5 * x[:, 0] + u[:, 0])[:, None]
        y[:, :, 1] = np.tile(np.repeat([-1., 1.], 2), 4)
        y[:, :, 3] = self.m.p.shock_scales[3] * np.tile([-1., 1.], 8)
        return y

    def move(self, x, u):
        return self.successors(x, u)[:, 1::2]

    def eliminate(self, x, v):
        return [(self.target(a) - u, np.broadcast_to(self.slopes, (len(a), 32, self.ns)))
                for a, u in zip(x, v, strict=True)]

    def measure(self, x, v):
        limit = max(np.max(abs(u - self.target(a))) for a, u in zip(x, v, strict=True))
        return dict(limit=limit, merit=limit)

    def known_tree(self):
        parent = self.center[None].copy()
        parent_u = self.target(parent)
        root = self.move(parent, parent_u).reshape(-1, self.ns)
        root_u = self.target(root)
        child = self.move(root, root_u).reshape(-1, self.ns)
        return [parent, root, child], [parent_u, root_u, self.target(child)]


class DeliveryClosure(unittest.TestCase):
    def test_weighted_prices_and_plan_have_owner_specific_marginal_utility(self):
        t = SimpleNamespace(mode='free', m=model((1., 2., 3.)))
        u = controls(t.m, [[2., 10., 1., 1., 2.], [6., 16., 2., 3., 1.]])
        state = np.array([.3, -.2, 11., 4.])
        expected = np.array([12. - 11., 10.6 - 11., 46. / 3. - 11., 4. - 10. / 3.])
        np.testing.assert_allclose(closure.reduced(t, state, u), expected, rtol=0., atol=5e-15)
        np.testing.assert_array_equal(closure.units(t), [10., 10., 10., 3.])
        t.mode = 'near'
        np.testing.assert_array_equal(closure.units(t), [10., 3., 3., 3.])

    def test_position_limits_require_premia_in_the_correct_direction(self):
        t = ToyTree()
        np.testing.assert_allclose(closure.reduced(t, t.shared, t.base), 0., atol=5e-15)
        reversed_position = t.shared.copy()
        reversed_position[:2] = [-1., 0.]
        np.testing.assert_allclose(
            closure.reduced(t, reversed_position, t.base), [0., -1.5, 0., 0.], atol=5e-15
        )

    def test_complex_step_selects_the_real_single_bound_face(self):
        t = ToyTree()
        u = controls(t.m, [[2., 8., 4., 1., 1.], [6., 18., 1., 1., 1.]])
        state = np.array([1., -.4, 13., 5.2])
        direction = np.array([.2, -.1, .3, -.4])
        u_direction = np.zeros_like(u)
        u_direction[1, 4] = .1
        u_direction[1, 0] = .2
        u_direction[1, 9] = .1
        # Owner 0 is fixed at +1. Owners 1 and 2 split its negative.
        # The extra consumption derivative lowers owner 1's price slope by .25.
        du = np.array([-.1, -.1]) + (np.array([.65, .9]) - .3) / 2.
        expected = np.array([du.sum(), .2, -.1 - (du[0] - du[1]) / 2.,
                             -.4 - .8 * 6. * .2])
        np.testing.assert_allclose(closure.reduced(t, state, u), 0., atol=5e-15)
        h = closure.K['step']
        complex_direction = closure.reduced(t, state + 1j * h * direction,
                                            u + 1j * h * u_direction).imag / h
        np.testing.assert_allclose(complex_direction, expected, rtol=0., atol=2e-15)
        h = 1e-5
        finite_direction = (closure.reduced(t, state + h * direction, u + h * u_direction)
                            - closure.reduced(t, state - h * direction, u - h * u_direction)) / (2 * h)
        np.testing.assert_allclose(finite_direction, expected, rtol=0., atol=3e-10)

    def test_schur_step_matches_full_bordered_system_and_finite_differences(self):
        t = SimpleNamespace(mode='free', m=model((1., 2., 3.)))
        levels = np.array([[2., 10., 1., 1., 2.], [6., 16., 2., 3., 1.]])
        u = controls(t.m, levels)
        state = np.array([.3, -.2, 11., 4.])
        x = np.zeros((2, 27))
        x[:, 14:18] = state
        g = np.zeros_like(u)
        g[:, FIELDS] = [[.02, .01, -.03, .04, .01], [-.02, .03, .02, -.04, .03]]
        d = np.zeros((2, 32, 27))
        d[0, 4, 14], d[1, 4, 15], d[1, 8, 17] = .2, -.1, .1
        d[0, 0, 14], d[1, 9, 14], d[0, 10, 15] = .05, .1, .2

        valuations = np.array([12., 10.6, 46. / 3.])
        plan = 10. / 3.
        weights = np.array([[2. / 3., .9, 1. / 9.], [1. / 3., .1, 8. / 9.]])
        direct = np.zeros((4, 4))
        direct[:3, 2], direct[3, 3] = -1., 1.
        local = np.zeros((4, 10))
        for node, ((q, p, *_), w) in enumerate(zip(levels, weights, strict=True)):
            offset = 5 * node
            local[:3, offset + 1] = p * w
            local[:3, offset + 2:offset + 5] = np.diag(-np.arange(1, 4) * w * (p - valuations))
            local[3, offset] = -q * w[0]
            local[3, offset + 2] = w[0] * (q - plan)

        residual = np.r_[valuations - state[2], state[3] - plan]
        slope = d[:, FIELDS, 14:18].reshape(10, 4)
        forcing = g[:, FIELDS].ravel()
        dense = np.block([[direct, local], [-slope, np.eye(10)]])
        expected = np.linalg.solve(dense, np.r_[-residual, forcing])[:4]
        step, condition = closure.shift(t, [x], [u], [(g, d)])
        np.testing.assert_allclose(step, expected, rtol=1e-12, atol=1e-12)
        jacobian = direct + local @ slope
        self.assertAlmostEqual(condition, np.linalg.cond(jacobian), places=11)

        h = 1e-5
        fd = np.column_stack([
            (closure.reduced(t, state + h * e, u + h * d[:, :, i + 14])
             - closure.reduced(t, state - h * e, u - h * d[:, :, i + 14])) / (2 * h)
            for i, e in enumerate(np.eye(4))
        ])
        np.testing.assert_allclose(jacobian, fd, rtol=0., atol=3e-10)
        fd_g = (closure.reduced(t, state, u + h * g)
                - closure.reduced(t, state, u - h * g)) / (2 * h)
        np.testing.assert_allclose(local @ forcing, fd_g, rtol=0., atol=3e-10)

    def test_advance_uses_updated_successors_and_leaves_inputs_unchanged(self):
        t = ToyTree()
        (_, root, child), (_, root_u, child_u) = t.known_tree()
        g = np.zeros_like(root_u)
        g[:, 0] = .16
        child_g = np.zeros_like(child_u)
        child_g[:, 2] = .04
        d = np.broadcast_to(t.slopes, (len(root), 32, t.ns))
        child_d = np.broadcast_to(t.slopes, (len(child), 32, t.ns))
        change = np.array([0., 0., -.2, .3])
        alpha = .25
        x, v = closure.advance(t, [root, child], [root_u, child_u],
                               [(g, d), (child_g, child_d)], change, alpha)
        dq = alpha * (.16 + .08 * .3)
        np.testing.assert_allclose(x[0][:, 14:18], root[:, 14:18] + alpha * change)
        np.testing.assert_allclose(v[0][:, 0], root_u[:, 0] + dq)
        np.testing.assert_allclose(v[0][:, 4], root_u[:, 4] + alpha * .03 * -.2)
        np.testing.assert_allclose(x[1][:, 0], child[:, 0] + dq)
        np.testing.assert_allclose(v[1][:, 2], child_u[:, 2] + alpha * .04 + .21 * dq)
        for expected, actual in zip([*t.known_tree()[0][1:], *t.known_tree()[1][1:]],
                                    [root, child, root_u, child_u], strict=True):
            np.testing.assert_array_equal(actual, expected)

    def test_control_returns_to_known_branch_after_changing_quote_and_plan(self):
        t = ToyTree()
        states, policy = t.known_tree()

        def independent_conditions(tree, x, u):
            values = tree.m.positive_anchor * np.exp(u[:, :24])
            w = 1. / values[:, 8:11]
            mean = np.sum(values[:, 4, None] * w, axis=0) / w.sum(0)
            plan = np.sum(values[:, 0] * w[:, 0]) / w[:, 0].sum()
            self.assertEqual(len(x), 16)
            np.testing.assert_array_equal(x[::2, 3], np.full(8, -.125))
            np.testing.assert_array_equal(x[1::2, 3], np.full(8, .125))
            quote = x[0, 16]
            gap = max(0., quote - mean[0], abs(mean[1] - quote), mean[2] - quote)
            return dict(plan=x[0, 17] - plan, all_owners=gap)

        def read_solution(tree, path, depth):
            self.assertIs(tree, t)
            self.assertEqual(depth, 5)
            return dict(artifact=t.origin), [None] * 3 + states, [None] * 3 + policy

        with (
            patch.object(closure.s, 'read_solution', side_effect=read_solution),
            patch.object(closure.op, 'necessary', side_effect=independent_conditions) as check,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = closure.control(Path('.'), t, depth=1)
        check.assert_called_once()
        self.assertGreater(result['start'], 1e-5)
        self.assertGreater(result['steps'], 0)
        self.assertLess(result['known'], 1e-12)
        self.assertLess(result['limit'], closure.K['internal'])
        self.assertLess(result['policy'], closure.K['required'])
        self.assertLess(result['controls'], closure.K['required'])


if __name__ == '__main__':
    unittest.main()
