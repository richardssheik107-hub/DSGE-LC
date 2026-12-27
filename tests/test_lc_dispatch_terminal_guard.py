import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_terminal_guard as guard


class TerminalGuardTests(unittest.TestCase):
    def test_leaf_replaces_worker_strict_minimum_only(self):
        m = SimpleNamespace(p=SimpleNamespace(debt_floors=(-.5, -.5, -.5)))
        t = SimpleNamespace(m=m)
        z = dict(next_bonds=np.array([[-.5, -.4, -.5]]))
        margins = dict(debt_W=np.array([0.]), debt_I=np.array([-.01]), debt_D=np.array([0.]),
                       urgency=np.array([-1.]), inv=np.array([0.]), net_fee=np.array([.3]),
                       collateral=np.array([.2]))
        x, v = np.zeros((1, 27)), np.zeros((1, 32))
        with (patch.object(guard.screen.accounts, 'detail', return_value=dict(margins=margins)),
              patch.object(guard.leaf, 'leaf', return_value=dict(worker_leaf_error=0.)) as leaf):
            errors, low = guard._leaf(t, x, v, z, dict(strict=-.01, wealth=.25))
            self.assertEqual(low, dict(strict=-.01, wealth=.25))
            self.assertEqual(errors, dict(worker_leaf_error=0.))
            margins['debt_I'][:] = .1
            _, low = guard._leaf(t, x, v, z, dict(strict=0., wealth=.25))
            self.assertEqual(low, dict(strict=.1, wealth=.25))
            self.assertEqual(leaf.call_count, 2)
            with self.assertRaisesRegex(ValueError, 'Original strict screen'):
                guard._leaf(t, x, v, z, dict(strict=.1))

    def test_last_dynamic_parent_keeps_old_equations_and_checks_all_terminal_twins(self):
        t = SimpleNamespace(ns=27, allocation=lambda s, u: dict(ordered=u[:, 0]))
        x, controls = np.zeros((2, 27)), np.zeros((16, 32))
        controls[:, 0] = np.arange(16)
        expanded = np.zeros((2, 16, 27))
        states, z = np.zeros((16, 27)), {}

        def audit(t, state, policy, allocation, minima):
            self.assertEqual((state.shape, policy.shape), ((32, 27), (32, 32)))
            np.testing.assert_array_equal(allocation['ordered'], np.repeat(np.arange(16), 2))
            self.assertEqual(minima['strict'], -.01)
            return dict(worker_leaf_error=.02), dict(strict=.04)

        with (patch.object(guard.screen, 'parent', side_effect=lambda *args: (dict(raw=.03),
                                                                             dict(strict=-.01))) as parent,
              patch.object(guard.screen.timed, 'transition', return_value=expanded),
              patch.object(guard, '_leaf', side_effect=audit) as leaf):
            errors, low = guard._parent(t, x, z, states, controls, False)
            self.assertEqual(low['strict'], -.01)
            self.assertNotIn('worker_leaf_error', errors)
            leaf.assert_not_called()
            errors, low = guard._parent(t, x, z, states, controls, True)
            self.assertEqual(low['strict'], .04)
            self.assertEqual(errors, dict(raw=.03, worker_leaf_error=.02))
            self.assertEqual([call.args[-1] for call in parent.call_args_list], [False, False])

    def test_counts_sixth_layer_and_keeps_dynamic_worker_rejections(self):
        m = SimpleNamespace(e=.25, pickup_r=.09375, loss=.99, c0=SimpleNamespace(q=1., commitment=1.),
                            p=SimpleNamespace(debt_floors=(-.5, -.5, -.5)))
        key = dict(cover=2., delta=(0., 0.), ratio=1.)
        opening = np.zeros(27)
        opening[17] = 1.
        opening[18] = 2. - m.e / m.loss - m.pickup_r
        states = [np.broadcast_to(opening, (8**j, 27)) for j in range(7)]
        controls = [np.broadcast_to(np.full(32, float(j)), (8**j, 32)) for j in range(7)]
        t = SimpleNamespace(s=opening, m=m, measure=lambda *_: dict(limit=0.))

        def accounts(t, x, v):
            layer = int(v[0, 0])
            debt = -.5 if layer == 6 else -.51 if layer == 5 else -.4
            z = dict(planned=x[:, 17], next_bonds=np.broadcast_to([debt, 0., 0.], (len(x), 3)))
            return z, {}, dict(strict=debt+.5)

        def audit_parent(t, x, z, y, u, terminal):
            self.assertEqual(terminal, u[0, 0] == 6)
            return {}, dict(strict=.25)

        with (patch.object(guard.screen.signed, '_opening', return_value=opening.copy()),
              patch.object(guard.screen.signed, '_innovation_error', return_value=0.),
              patch.object(guard.screen.accounts, 'controls', side_effect=accounts),
              patch.object(guard.screen.arrival.s.d, 'margins', return_value=[dict(nonpositive=0, over=0)]),
              patch.object(guard, '_parent', side_effect=audit_parent),
              patch.object(guard, '_leaf', return_value=(dict(worker_leaf_error=0.), dict(strict=.25)))):
            result = guard._check_sign(t, states, controls, key, 1)
        self.assertEqual(result['branches'], 599184)
        self.assertEqual(result['worker_binding'], 8**6)
        self.assertFalse(result['passed'])
        self.assertLess(result['bad']['strict'], 0.)

    def test_signed_roots_keep_original_opening_and_restore_tree_state(self):
        m = SimpleNamespace(title_excluded=0., pickup_r=.09375, e=.25, late=.25, flex_k=2., u=2.,
                            p=SimpleNamespace(shock_scales=(1., 1., 1., .2)))
        original = np.full(27, 9.)
        t = SimpleNamespace(ix=1, mode='near', closure='worker', ns=27, nu=32, m=m, s=original)
        x = [np.broadcast_to(np.zeros(27), (8**j, 27)) for j in range(7)]
        v = [np.broadcast_to(np.zeros(32), (8**j, 32)) for j in range(7)]
        key = dict(sign=5, cover=2., ratio=1., delta=(0., 0.))
        gaps = []

        def opening(t, cover, sign, ratio, delta):
            state = np.zeros(27)
            state[3] = .2 if sign == 5 else -.2
            return state

        def rebuild(t, states, controls, gap):
            gaps.append((float(t.s[3]), gap))
            return [t.s[None].copy()]

        with (patch.object(guard.screen.timed, 'center'),
              patch.object(guard.screen.old, 'root', side_effect=opening),
              patch.object(guard.screen.model, 'opening', side_effect=lambda m, state: state),
              patch.object(guard, '_states', side_effect=rebuild),
              patch.object(guard, '_check_sign', side_effect=lambda t, x, v, key, s: dict(sign=s))):
            self.assertEqual(guard.verify(t, x, v, key), [dict(sign=5), dict(sign=4)])
        self.assertEqual(gaps, [(.2, 0.), (-.2, .4)])
        self.assertIs(t.s, original)

    def test_replay_rejects_drift_outside_the_persistent_collateral_coordinate(self):
        opening = np.zeros(27)
        opening[3] = -.2
        m = SimpleNamespace(p=SimpleNamespace(shock_persistence=(.5, .5, .5, .5)))
        t = SimpleNamespace(m=m, ns=27, s=opening, allocation=lambda x, v: {})

        def move(x, z):
            next_state = x.copy()
            next_state[:, 3] *= .5
            next_state[:, 18] = 1.e-4
            return np.broadcast_to(next_state[:, None, :], (len(x), 8, 27))

        t.move = move
        x, v = [], []
        for j in range(7):
            row = opening.copy()
            row[3] = .2 * .5**j
            x.append(np.broadcast_to(row, (8**j, 27)))
            v.append(np.broadcast_to(np.zeros(32), (8**j, 32)))
        with self.assertRaises(AssertionError):
            guard._states(t, x, v, .4)
