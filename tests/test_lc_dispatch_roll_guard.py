import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_roll_guard as guard


class RollGuardTests(unittest.TestCase):
    def setUp(self):
        self.key = dict(sign=1, cover=2., ratio=1., delta=(0., 0.))
        self.m = SimpleNamespace(ns=27, c0=SimpleNamespace(q=1., commitment=1.),
                                 title_excluded=0., tau=.5, e=.25, loss=1., pickup_r=0.,
                                 p=SimpleNamespace(shock_scales=(.1, .1, .1, .2),
                                                   shock_persistence=(.5, .5, .5, .5)))

    def test_full_root_transition_checks_sixteen_and_positive_sign_is_tightest(self):
        m = self.m
        m.now, m.primitive = .5, [.2]
        m.eps = np.repeat([-1.] * 4 + [1.] * 4, 2)[:, None]
        tree = SimpleNamespace(ns=27, m=m)
        state = np.zeros((1, 27))
        z = dict(h=np.array([[.125, .375, -.5]]), forward=np.array([2.]), inv=np.array([.5]),
                 held=np.array([.25]))
        expanded = np.zeros((1, 16, 27))
        expanded[0, :, 0] = .1 * m.eps[:, 0]
        expanded[0, :, 3] = np.tile([-.2, .2], 8)
        expanded[:, :, 14:16] = z['h'][:, None, :2]
        expanded[:, :, 16] = 2.
        expanded[:, :, 18] = .5
        m.successors = lambda x, value: expanded.copy()
        choices = np.broadcast_to(np.arange(8)[:, None], (8, 32))
        margin = np.tile([.5, .25], 8)

        def controls(t, children, repeated):
            np.testing.assert_array_equal(children, expanded[0])
            np.testing.assert_array_equal(repeated[:, 0], np.repeat(np.arange(8), 2))
            return (dict(spot=np.full(16, 3.), held_old=np.full(16, .25), collateral=margin),
                    {}, dict(collateral=float(margin.min())), np.tile(z['h'], (16, 1)), margin, None)

        with (patch.object(guard.screen.timed, 'transition', return_value=expanded.copy()),
              patch.object(guard.screen.accounts, 'controls', side_effect=controls) as checked):
            stored = expanded[0, 1::2].copy()
            errors, low = guard._root_transition(tree, state, z, stored, choices)
            self.assertEqual(checked.call_count, 1)
            self.assertEqual(max(errors.values()), 0.)
            self.assertEqual(low['collateral'], .25)
            margin[0] = .125
            stored[0, 18] -= .25
            errors, _ = guard._root_transition(tree, state, z, stored, choices)
            self.assertEqual(errors['pair'], .125)
            self.assertEqual(errors['transition'], .25)
            self.assertEqual(errors['stock_link'], .25)
            with self.assertRaisesRegex(ValueError, 'Full root support'):
                guard._root_transition(tree, state, z, stored, choices[:-1])

    def signed_case(self):
        def root(t, cover, sign, *args):
            state = np.zeros(27)
            state[3] = .2 if sign else -.2
            state[17] = 1.
            state[18] = cover - .25
            return state

        def states(t, controls):
            rows = [t.s[None].copy()]
            for j, u in enumerate(controls[1:], start=1):
                state = np.zeros((len(u), 27))
                state[:, 3] = t.s[3] * .5**j
                rows.append(state)
            return rows

        def measure(x, v):
            self.assertEqual([int(u[0, 0]) for u in v], [1, 2, 3, 4, 5])
            return dict(limit=0.)

        tree = SimpleNamespace(m=self.m, ns=27, measure=measure)
        tree.s = root(tree, 2., 1)
        controls = [np.full((8**i, 32), float(i)) for i in range(6)]
        return tree, states(tree, controls), controls, root, states

    def test_scans_only_future_euler_and_reports_both_signs(self):
        t, X, V, root, rebuild = self.signed_case()
        original = t.s
        saw = {}
        violation = {'raw': 0., 'scaled': 0.}
        ledger = {'E33.budget_W': 0.}
        terminal_errors = {'leaf_raw': 0.}

        def accounts(tree, state, policy):
            return {'planned': np.zeros(len(state))}, ledger, dict(collateral=.25)

        def parent(tree, state, z, child, policy, terminal):
            j = int(policy[0, 0]) - 1
            self.assertIn(j, (1, 2, 3, 4), 'The root must not use a dynamic Euler check')
            self.assertEqual(terminal, j == 4)
            key = int(tree.s[3] > 0.), j
            saw[key] = saw.get(key, 0) + len(state)
            return violation.copy(), dict(collateral=.25)

        def frozen(tree, state, z, child, policy):
            self.assertEqual(policy.shape, (8, 32))
            self.assertEqual(policy[0, 0], 1.)
            return dict(transition=0.), dict(collateral=.25)

        with (patch.object(guard.screen.old, 'root', side_effect=root),
              patch.object(guard.screen.signed, '_opening', side_effect=root),
              patch.object(guard.screen.model, 'opening', side_effect=lambda m, x: x),
              patch.object(guard.screen.arrival.b, 'states', side_effect=rebuild),
              patch.object(guard.screen.signed, '_innovation_error', return_value=0.),
              patch.object(guard.screen.accounts, 'controls', side_effect=accounts),
              patch.object(guard.screen, 'parent', side_effect=parent),
              patch.object(guard.screen.leaf, 'leaf', side_effect=lambda *a: terminal_errors),
              patch.object(guard.screen.arrival.s.d, 'margins', return_value=[dict(nonpositive=0, over=0)]),
              patch.object(guard, '_root_transition', side_effect=frozen) as root_check):
            rows = guard.future(t, X, V, self.key)
            self.assertEqual(root_check.call_count, 2)
            self.assertEqual(saw, {(sign, j): 8**j for sign in (0, 1) for j in range(1, 5)})
            self.assertEqual([(r['sign'], r['passed'], r['branches'], r['root_branches']) for r in rows],
                             [(1, True, 74880, 16), (0, True, 74880, 16)])
            for errors, key in ((violation, 'raw'), (violation, 'scaled'), (ledger, 'E33.budget_W'),
                                (terminal_errors, 'leaf_raw')):
                errors[key] = .01
                rows = guard.future(t, X, V, self.key)
                self.assertTrue(all(not r['passed'] and key in r['failed'] for r in rows))
                errors[key] = 0.
        self.assertIs(t.s, original)

    def test_rejects_missing_layers_and_misaligned_reconstruction(self):
        t, X, V, root, rebuild = self.signed_case()
        original = t.s
        with self.assertRaisesRegex(ValueError, 'Five transitions'):
            guard.future(t, X[:-1], V[:-1], self.key)
        with self.assertRaisesRegex(ValueError, 'Complete finite'):
            guard.future(t, X, [*V[:-1], V[-1][:-1]], self.key)
        with (patch.object(guard.screen.old, 'root', side_effect=root),
              patch.object(guard.screen.model, 'opening', side_effect=lambda m, x: x),
              patch.object(guard.screen.arrival.b, 'states', side_effect=rebuild)):
            tilted = [X[0], X[1].copy(), *X[2:]]
            tilted[1][0, 18] = .01
            with self.assertRaises(AssertionError):
                guard.future(t, tilted, V, self.key)
        self.assertIs(t.s, original)
