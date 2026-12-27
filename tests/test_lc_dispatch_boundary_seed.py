"""Synthetic #648 terminal initialization and joint replay without private archives."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_boundary_seed as seed


class LinearBlock:
    """Parent control sets all eight child states. Each leaf targets its state."""
    ns = 27
    m = SimpleNamespace(p=SimpleNamespace(debt_floors=(0., -.5, -.5)))

    def __init__(self):
        self.calls = []

    def allocation(self, x, v):
        return dict(next_bonds=v[:, 10:14])

    def move(self, x, z):
        y = np.repeat(x, 8, axis=0)
        y[:, 0] = np.repeat(z['next_bonds'][:, 0], 8)
        return y

    def residual(self, x, v, scaled):
        r = np.zeros_like(v)
        r[:, 10] = v[:, 10]-x[:, 0]
        return r

    def equations(self, x, z, later, scaled):
        r = np.zeros((len(x), 32))
        r[:, 7] = z['next_bonds'][:, 0]-1.
        return r

    def measure(self, x, v):
        peaks = [float(np.max(abs(v[-1][:, 10]-x[-1][:, 0])))]
        if len(v) == 2:
            peaks.insert(0, float(np.max(abs(v[0][:, 10]-1.))))
        return dict(raw=peaks, score=peaks, merit=max(peaks), limit=max(peaks))

    def eliminate(self, x, v):
        self.calls.append(tuple(len(layer) for layer in v))
        return [np.ones(len(u))-u[:, 10] if len(v) == 2 else x[-1][:, 0]-u[:, 10] for u in v]

    def trial(self, x, v, update, alpha):
        y, w = [a.copy() for a in x], [b.copy() for b in v]
        for u, step in zip(w, update, strict=True):
            u[:, 10] += alpha*step
        if len(w) == 2:
            y[1] = self.move(y[0], self.allocation(y[0], w[0]))
        return y, w


class BoundarySeedTest(unittest.TestCase):
    def setUp(self):
        self.t = LinearBlock()
        self.x = [np.zeros((2, 27)), np.zeros((16, 27))]
        self.v = [np.zeros((2, 32)), np.zeros((16, 32))]
        self.v[-1][:, 10] = np.arange(16)

    def test_initialize_backtracks_all_siblings_without_modifying_saved_controls(self):
        attempt = self.t.trial
        def reject_first(x, v, update, alpha):
            if len(self.t.calls) == 1 and alpha == 1.:
                raise FloatingPointError('synthetic failed full step')
            return attempt(x, v, update, alpha)

        with patch.object(self.t, 'trial', side_effect=reject_first):
            new, check = seed.initialize(self.t, self.x, self.v)
        self.assertEqual(self.t.calls, [(16,), (16,)])
        self.assertEqual(check['steps'], [.5, 1.])
        self.assertEqual((check['limit'], check['bound']), (0., 16))
        np.testing.assert_array_equal(new[:, 10], 0.)
        self.assertFalse(np.shares_memory(new, self.v[-1]))
        np.testing.assert_array_equal(self.v[-1][:, 10], np.arange(16))

    def test_failed_initializer_keeps_failure_and_skips_joint_solve(self):
        with patch.object(self.t, 'trial', return_value=([self.x[-1]], [self.v[-1]])) as trial, \
                patch.object(seed.base, 'solve') as solve:
            result = seed.diagnose(self.t, self.x, self.v)
        self.assertEqual(trial.call_count, seed.P['backtrack']+1)
        solve.assert_not_called()
        self.assertIsNone(result['combined'])
        self.assertNotIn('frozen_parent', result)
        self.assertEqual(result['initializer']['steps'], [])
        self.assertEqual(result['initializer']['limit'], 15.)

    def test_recompute_parent_and_all_successors_after_terminal_success(self):
        result = seed.diagnose(self.t, self.x, self.v)
        self.assertEqual((result['parents'], result['leaves']), (2, 16))
        self.assertEqual(self.t.calls, [(16,), (2, 16)])
        self.assertEqual(result['initializer']['limit'], 0.)
        self.assertEqual(result['frozen_parent']['peak_at'], [0, 'raw', 7])
        joint = result['combined']
        self.assertEqual(joint['initial'], result['frozen_parent']['limit'])
        self.assertEqual((joint['initial'], joint['steps'], joint['stop']), (1., [1.], 'internal'))
        self.assertEqual(joint['final'], joint['first_full'])
        self.assertEqual((joint['final']['limit'], joint['final']['bound']), (0., 0))
        self.assertEqual((joint['final']['dynamic_min'], joint['final']['leaf_min']), (1., 1.))
        np.testing.assert_array_equal(self.x[-1], 0.)
        np.testing.assert_array_equal(self.v[0], 0.)
        np.testing.assert_array_equal(self.v[-1][:, 10], np.arange(16))

    def test_internal_threshold_is_inclusive_and_requires_no_leaf_step(self):
        self.v[-1][:, 10] = seed.P['internal']
        result = seed.diagnose(self.t, self.x, self.v)
        self.assertEqual(result['initializer']['steps'], [])
        self.assertEqual(result['initializer']['limit'], seed.P['internal'])
        self.assertEqual(self.t.calls, [(2, 16)])
        self.assertIsNotNone(result['combined'])

    def test_leaf_step_cannot_change_the_inherited_state(self):
        def changed_state(x, v, update, alpha):
            y, w = LinearBlock.trial(self.t, x, v, update, alpha)
            y[0][0, 1] += .01
            return y, w
        with patch.object(self.t, 'trial', side_effect=changed_state), self.assertRaises(AssertionError):
            seed.initialize(self.t, self.x, self.v)
