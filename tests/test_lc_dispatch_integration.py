"""Public synthetic integration tests for #605 and #609. No archives or solution search."""
import unittest
from types import MethodType

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scripts.lc_evidence import (dispatch_guard as guard, dispatch_market605 as market,
                                 dispatch_model as model, live_credit, live_floor)
from tests.test_lc_dispatch_leaf import tree


def synthetic(n=2):
    # Use the existing public steady-state fixture in place of an archive-backed constructor.
    base, x, v = tree(n)
    t = live_floor.Floor.__new__(live_floor.Floor)
    for key in ('m', 'n', 'ns', 'nu', 'extra', 'closure', 'h', 'center', 'policy',
                'fixed', 'consumption', 'clock', 'lam', 's'):
        setattr(t, key, getattr(base, key))
    t.place = 3 + list(t.fixed).index(17)
    t.prob = np.full(8, .125)
    t.original_residual = t.residual
    t.inner = MethodType(base.inner.__func__, t)
    t.unconstrained = t.equations
    t.equations = MethodType(live_credit.equations, t)
    t.residual = MethodType(live_credit.residual, t)
    return t, x, v


class DispatchIntegration(unittest.TestCase):
    def test_identity_preserves_parent_rows_states_and_all_native_allocations(self):
        t, x, v = synthetic()
        v[:, 0] = [.006, -.007]
        v[:, 2] = [-.02, .01]
        child = np.repeat(v, 8, axis=0)
        child[:, 4] = np.linspace(-.02, .03, len(child))
        unmodified = t.allocation(x, v)
        states = t.move(x, unmodified)
        errors = [t.residual(x, v, child, scaled) for scaled in (True, False)]
        with model.installed(t, 'identity'):
            current = t.allocation(x, v)
            for name, value in unmodified.items():
                assert_array_equal(current[name], value, err_msg=name)
            assert_array_equal(model.observed(t.m, current), unmodified['physical'])
            assert_array_equal(t.move(x, current), states)
            for scaled, expected in zip((True, False), errors):
                assert_array_equal(t.residual(x, v, child, scaled), expected)

    def test_invalid_nesting_does_not_unwind_outer_changes(self):
        t, x, v = synthetic()
        m = t.m
        entry = t.s
        hooks = (t.equations, t.residual, m.recover, m.conditions)
        for install, arm in ((model.installed, 'joint_title'), (guard.installed, 'half')):
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                with install(t, arm) as current:
                    self.assertIs(current, t)
                    t.s = model.opening(m, entry)
                    active = (t.equations, t.residual, m.recover, m.conditions, t.s)
                    before = t.residual(x, v)
                    for nested in (guard.installed(t, 'quarter'), model.installed(t, 'flex')):
                        with self.assertRaises(ValueError), nested:
                            self.fail('Same-model overlap accepted')
                        current = (t.equations, t.residual, m.recover, m.conditions, t.s)
                        for old, new in zip(active, current, strict=True):
                            self.assertIs(old, new)
                        assert_array_equal(t.residual(x, v), before)
                    raise RuntimeError('interrupted')
            self.assertIs(t.s, entry)
            self.assertEqual((t.equations, t.residual, m.recover, m.conditions), hooks)
            self.assertFalse({'pickup_r', 'flex_k', 'title_excluded', 'guard_rho',
                              'recover', 'conditions'} & vars(m).keys())

    def test_two_independent_trees_can_use_different_arms_at_once(self):
        first, x, v = synthetic()
        second, _, _ = synthetic()
        v[:, 0] = [-.006, .008]
        unguarded = second.residual(x, v)
        with guard.installed(first, 'both_half'):
            before = first.residual(x, v)
            with guard.installed(second, 'quarter', .5):
                self.assertEqual((first.m.guard_rho, second.m.guard_rho), (.5, .125))
                self.assertEqual((second.m.pickup_r, second.m.flex_k), (0., 0.))
                self.assertGreater(first.m.pickup_r, 0.)
                self.assertGreater(first.m.flex_k, 0.)
                assert_array_equal(first.residual(x, v), before)
                self.assertTrue(np.all(before[:, 17] < second.residual(x, v)[:, 17]))
            assert_array_equal(first.residual(x, v), before)
            assert_array_equal(second.residual(x, v), unguarded)
        assert_array_equal(first.residual(x, v), unguarded)

    def test_half_step_scales_only_the_new_guard_and_replays_full_step(self):
        t, x, v = synthetic()
        m = t.m
        v[:, 2] = [.01, -.02]
        x[:, 5] *= [1.01, .98]
        child = np.repeat(v, 8, axis=0)
        with model.installed(t, 'both'):
            prior = t.allocation(x, v)
            parent = {s: t.residual(x, v, child, s) for s in (True, False)}
            leaf = {s: t.residual(x, v, None, s) for s in (True, False)}
        full = []
        for step in (1., .5, 1.):
            with guard.installed(t, 'both_half', step):
                self.assertEqual(m.guard_rho, .5*step)
                z = t.allocation(x, v)
                for key in prior:
                    assert_array_equal(z[key], prior[key], err_msg=key)
                due = .75*m.positive_anchor[2]*np.exp(v[:, 2]) + .25*x[:, 5]
                gap = prior['inv'] - .5*step*.5*.75*due/m.loss
                active = gap/m.qref < parent[True][:, 19]
                self.assertTrue(np.all(active == (step == 1.)))
                for scaled in (True, False):
                    expect = parent[scaled].copy()
                    expect[active, 19] = gap[active]/(m.qref if scaled else 1.)
                    actual = t.residual(x, v, child, scaled)
                    assert_allclose(actual, expect, atol=1.e-13, rtol=0.)
                    terminal = leaf[scaled].copy()
                    terminal[:, 17] = np.minimum(terminal[:, 17], gap/m.qref)
                    assert_allclose(t.residual(x, v, None, scaled), terminal, atol=1.e-13, rtol=0.)
                if step == 1.:
                    full.append(actual)
        assert_array_equal(full[0], full[1])

    def test_accelerator_restores_class_method_on_failure_and_keeps_guard(self):
        t, x, v = synthetic(1)
        original = t.block
        with guard.installed(t, 'half'):
            guarded = t.residual
            with self.assertRaisesRegex(RuntimeError, 'stop'), guard.accelerated(t) as counts:
                with self.assertRaises(ValueError), guard.accelerated(t):
                    self.fail('Double acceleration accepted')
                t.block(x, v, None)
                self.assertEqual(counts, dict(blocks=1, checked=1, parents=0))
                raise RuntimeError('stop')
            self.assertNotIn('block', vars(t))
            self.assertEqual(t.block, original)
            self.assertIs(t.residual, guarded)
            self.assertEqual(t.m.guard_rho, .5)

    def test_title_and_old_paid_batch_are_adjusted_once_at_opening(self):
        t, x, _ = synthetic()
        m = t.m
        initial = x[0].copy()
        initial[18] *= 2
        initial[19] = .75*initial[5] + .25*1.13*initial[5]
        copy = initial.copy()
        for arm, step, title in (('both', 1., 0.), ('joint_title', .5, .5),
                                 ('joint_title', 1., 1.), ('identity', 1., 0.)):
            with model.installed(t, arm, step):
                batch = m.pickup_r*1.13*initial[5]
                protected = .25*initial[19]/m.loss
                opening = model.opening(m, initial)
                survey = opening[18]+protected+batch - title*(.5*protected+batch)
                self.assertAlmostEqual(survey, initial[18]+protected)
                assert_array_equal(initial, copy)
                self.assertFalse(np.shares_memory(opening, initial))
        initial[18] = 0.
        with self.assertRaises(ValueError), model.installed(t, 'pickup'):
            model.opening(m, initial)
        with model.installed(t, 'title'):
            self.assertGreater(model.opening(m, initial)[18], 0.)

    def test_delayed_target_uses_its_own_parent_and_surviving_paid_batch(self):
        t, x, v = synthetic(1)
        m = t.m
        with model.installed(t, 'joint_title'):
            states = [model.opening(m, x[0])[None]]
            controls = [np.repeat(v, 8**j, axis=0) for j in range(5)]
            for j, u in enumerate(controls[:-1]):
                u[:, 0] = .002*j + np.linspace(-.003, .003, len(u))
                u[:, 2] = .006*j + np.linspace(-.004, .004, len(u))
                z = t.allocation(states[j], u)
                states.append(t.move(states[j], z).reshape(-1, t.ns))
            regular, _ = market.path(t, states, controls, 1)
            delayed, flows = market.path(t, states, controls, 2)
            self.assertEqual([len(a) for a in delayed], [64, 512])
            for earlier, later in zip(regular[1:], delayed, strict=True):
                assert_array_equal(earlier, later)
            order = m.positive_anchor[2]*np.exp(controls[0][0, 2])
            recent = np.repeat(m.positive_anchor[2]*np.exp(controls[1][:, 2]), 8)
            denom = np.repeat(m.positive_anchor[0]*np.exp(controls[1][:, 0]), 8)
            paid = .5*.25*.75
            received = (.75-paid)*recent + (.25+m.loss*paid)*order
            assert_allclose(flows['picked'], received/denom, atol=1.e-13, rtol=0.)
            assert_allclose(flows['held'], paid*(recent-order)/denom, atol=1.e-13, rtol=0.)
            assert_allclose(flows['observed'], flows['entitled'], atol=1.e-13, rtol=0.)
            assert_allclose(delayed[0][:, 1], controls[2][:, 0]-np.repeat(controls[1][:, 0], 8),
                            atol=1.e-13, rtol=0.)
