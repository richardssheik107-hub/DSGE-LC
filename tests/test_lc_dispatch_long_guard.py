import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_long_guard as guard


class LongGuardTests(unittest.TestCase):
    def setUp(self):
        self.sigma, self.rho = .2, .5
        self.opening = np.zeros(27)
        self.opening[[0, 3, 5, 18]] = [.125, .25, 2., 3.]
        self.original = np.full(27, 4.)
        p = SimpleNamespace(shock_scales=[1., 1., 1., self.sigma],
                            shock_persistence=[.5, .5, .5, self.rho])
        self.tree = SimpleNamespace(m=SimpleNamespace(p=p), s=self.original)
        self.v = [np.broadcast_to(np.full(32, float(j)), (8**j, 32)) for j in range(6)]
        self.x = self.rebuild(SimpleNamespace(s=self.opening), self.v)

    def rebuild(self, t, controls):
        rows = []
        for j, v in enumerate(controls):
            state = t.s.copy()
            state[3] *= self.rho**j
            rows.append(np.broadcast_to(state, (len(v), 27)))
        return rows

    def test_low_parent_offset_starts_one_transition_after_parent(self):
        signed = []

        def audit(tree, states, controls, sign, replay_error):
            self.assertIs(controls, self.v)
            self.assertLessEqual(replay_error, 1.e-11)
            signed.append((sign, tree.s.copy(), [x[0].copy() for x in states]))
            return dict(sign=sign)

        with (patch.object(guard.screen.timed, 'center'),
              patch.object(guard.screen.arrival.b, 'states', side_effect=self.rebuild),
              patch.object(guard, '_check', side_effect=audit)):
            self.assertEqual(guard.child(self.tree, self.x, self.v, self.opening, 7),
                             [dict(sign=7), dict(sign=6)])
        self.assertIs(self.tree.s, self.original)
        np.testing.assert_array_equal(signed[0][1], self.opening)
        self.assertAlmostEqual(signed[0][1][3] - signed[1][1][3], 2.*self.sigma*self.rho)
        for j, (a, b) in enumerate(zip(signed[0][2], signed[1][2], strict=True)):
            gap = np.zeros(27)
            gap[3] = 2.*self.sigma*self.rho**(j + 1)
            np.testing.assert_allclose(a - b, gap, atol=1.e-11, rtol=0.)

    def test_does_not_reallocate_opening_and_rejects_noncollateral_drift(self):
        wrong = self.opening.copy()
        wrong[18] += 1.e-12
        with self.assertRaisesRegex(ValueError, 'Exact inherited'):
            guard.child(self.tree, self.x, self.v, wrong, 1)
        with self.assertRaisesRegex(ValueError, 'Signed opening index'):
            guard.child(self.tree, self.x, self.v, self.opening, 0)
        with self.assertRaisesRegex(ValueError, 'Five transitions'):
            guard.child(self.tree, self.x[:-1], self.v[:-1], self.opening, 1)

        def broken(t, controls):
            rebuilt = self.rebuild(t, controls)
            if t.s[3] < self.opening[3]:
                rebuilt[2] = rebuilt[2].copy()
                rebuilt[2][3, 18] -= .25
            return rebuilt

        with (patch.object(guard.screen.timed, 'center'),
              patch.object(guard.screen.arrival.b, 'states', side_effect=broken),
              patch.object(guard, '_check', return_value={}) as audit):
            with self.assertRaises(AssertionError):
                guard.child(self.tree, self.x, self.v, self.opening, 1)
            self.assertEqual(audit.call_count, 1)
        self.assertIs(self.tree.s, self.original)

    def test_child_root_and_all_four_later_parent_layers_are_dynamic(self):
        counts = {}
        errors = {'raw': 0., 'scaled': 0.}
        margins = dict(over=0, nonpositive=0)

        def measure(states, controls):
            self.assertEqual([int(v[0, 0]) for v in controls], list(range(6)))
            return dict(limit=0.)

        self.tree.measure = measure

        def accounts(t, state, policy):
            return dict(planned=np.zeros(len(state))), {}, dict(collateral=.25)

        def parent(t, state, z, y, u, terminal):
            j = int(u[0, 0]) - 1
            self.assertEqual((len(y), len(u)), (8*len(state), 8*len(state)))
            self.assertEqual(terminal, j == 4)
            counts[j] = counts.get(j, 0) + len(state)
            return errors.copy() if j == 0 else {}, dict(collateral=.25)

        with (patch.object(guard.screen.accounts, 'controls', side_effect=accounts),
              patch.object(guard.screen.signed, '_innovation_error', return_value=0.),
              patch.object(guard.screen, 'parent', side_effect=parent),
              patch.object(guard.screen.leaf, 'leaf', return_value={'leaf_raw': 0.}) as leaf,
              patch.object(guard.screen.arrival.s.d, 'margins', return_value=[margins])):
            valid = guard._check(self.tree, self.x, self.v, 1, 0.)
            self.assertTrue(valid['passed'])
            self.assertEqual(valid['branches'], 74896)
            self.assertEqual(counts, {j: 8**j for j in range(5)})
            self.assertEqual(sum(len(call.args[1]) for call in leaf.call_args_list), 32768)
            errors['scaled'] = .1
            bad_root = guard._check(self.tree, self.x, self.v, 0, 0.)
            self.assertFalse(bad_root['passed'])
            self.assertEqual(bad_root['failed'], dict(scaled=.1))
            errors['scaled'] = 0.
            margins['over'] = 1
            self.assertFalse(guard._check(self.tree, self.x, self.v, 0, 0.)['passed'])
