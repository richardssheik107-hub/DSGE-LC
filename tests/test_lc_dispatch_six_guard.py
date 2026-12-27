import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_six_guard as guard


class SixGuardTests(unittest.TestCase):
    def setUp(self):
        self.sigma, self.rho = .2, .5
        self.opening = np.zeros(27)
        self.opening[[0, 3, 18]] = [.125, .25, 3.]
        self.original = np.full(27, 4.)
        p = SimpleNamespace(shock_scales=[1., 1., 1., self.sigma],
                            shock_persistence=[.5, .5, .5, self.rho])
        self.t = SimpleNamespace(ns=27, m=SimpleNamespace(p=p), s=self.original,
                                 allocation=lambda state, policy: policy, move=self.move)
        self.v = [np.broadcast_to(np.full(32, float(j)), (8**j, 32)) for j in range(7)]
        self.x = [self.layer(j) for j in range(7)]

    def layer(self, j):
        row = self.opening.copy()
        row[3] *= self.rho**j
        return np.broadcast_to(row, (8**j, 27))

    def move(self, state, policy):
        rebuilt = state.copy()
        rebuilt[:, 3] *= self.rho
        return np.broadcast_to(rebuilt[:, None, :], (len(state), 8, 27))

    def test_low_parent_offset_starts_after_one_transition_and_decays_to_leaf(self):
        result, offsets = [], []

        def audit(t, states, controls, sign, replay_error):
            self.assertIs(controls, self.v)
            self.assertLessEqual(replay_error, 1.e-11)
            offsets.append([r[-1, 3] for r in states])
            self.assertEqual(len(states[-1]), 8**6)
            result.append(dict(sign=int(sign), passed=True))
            return result[-1]

        with (patch.object(guard.screen.timed, 'center'),
              patch.object(guard, '_check', side_effect=audit)):
            rows = guard.child(self.t, self.x, self.v, self.opening, np.int64(7))
        self.assertEqual(rows, [dict(sign=7, passed=True), dict(sign=6, passed=True)])
        np.testing.assert_allclose(np.subtract(*offsets),
                                   [2. * self.sigma * self.rho**(j + 1) for j in range(7)],
                                   atol=1.e-11, rtol=0.)
        self.assertIs(self.t.s, self.original)
        np.testing.assert_array_equal(self.opening[[0, 3, 18]], [.125, .25, 3.])

    def test_reject_short_tree_wrong_opening_sign_and_state_drift(self):
        with self.assertRaisesRegex(ValueError, 'Six transitions'):
            guard.child(self.t, self.x[:-1], self.v[:-1], self.opening, 1)
        other = self.opening.copy()
        other[18] += 1.e-12
        with self.assertRaisesRegex(ValueError, 'Exact inherited'):
            guard.child(self.t, self.x, self.v, other, 1)
        with self.assertRaisesRegex(ValueError, 'Signed opening index'):
            guard.child(self.t, self.x, self.v, self.opening, 2)

        wrong = self.x.copy()
        wrong[1] = wrong[1].copy()
        wrong[1][3, 18] -= .01
        with patch.object(guard.screen.timed, 'center'), self.assertRaises(AssertionError):
            guard.child(self.t, wrong, self.v, self.opening, 1)
        self.assertIs(self.t.s, self.original)

    def test_all_dynamic_and_terminal_rows_keep_the_original_gates(self):
        nodes, leaves = Counter(), Counter()

        def accounts(t, state, policy):
            return dict(planned=np.zeros(len(state))), {}, dict(collateral=.25)

        def parent(t, state, z, y, u, terminal):
            layer = int(u[0, 0]) - 1
            self.assertEqual((len(y), len(u)), (8 * len(state), 8 * len(state)))
            self.assertEqual(terminal, layer == 5)
            nodes[layer] += len(state)
            # Reject a residual in the last dynamic layer while checking all nodes.
            errors = {'scaled': .1 if terminal else 0., 'raw': 0.}
            return errors, dict(collateral=.25)

        def leaf(t, state, policy, z):
            leaves[int(policy[0, 0])] += len(state)
            return dict(leaf_raw=0.)

        margins = [dict(nonpositive=0, over=0)]
        self.t.measure = lambda states, controls: dict(limit=0.)
        with (patch.object(guard.screen.accounts, 'controls', side_effect=accounts),
              patch.object(guard.screen.signed, '_innovation_error', return_value=0.),
              patch.object(guard.screen, 'parent', side_effect=parent),
              patch.object(guard.screen.leaf, 'leaf', side_effect=leaf),
              patch.object(guard.screen.arrival.s.d, 'margins', return_value=margins)):
            verdict = guard._check(self.t, self.x, self.v, 1, 0.)
        self.assertEqual(nodes, {j: 8**j for j in range(6)})
        self.assertEqual(leaves, {6: 8**6})
        self.assertEqual(verdict['branches'], 599184)
        self.assertFalse(verdict['passed'])
        self.assertEqual(verdict['failed'], {'scaled': .1})
