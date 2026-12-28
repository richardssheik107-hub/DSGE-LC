"""Test surprise revocation on an affine original continuation."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_defer_solve as solve, dispatch_revoke_problem as revoke
from scripts.lc_evidence import live_continuation, live_tree


class PlainTree(live_tree.Tree):
    ns, nu, lam, adjust, id = 27, 32, 1., 1., 0
    measure = live_continuation.Continuation.measure

    def __init__(self):
        self.m = SimpleNamespace(pickup_r=.09375, e=.25, late=.25,
                                 c0=SimpleNamespace(wage=2., output=3.))
        self.clock = self.m
        self.s = np.full(27, -32.)
        self.trace = ['original']

    def state(self, v):
        raise AssertionError('Do not rebuild the original opening')

    def allocation(self, x, v):
        assert x.shape == (len(v), 27) and v.shape[1] == 32
        return {'v': v}

    def move(self, x, z):
        state = np.repeat(x[:, None, :], 8, axis=1)
        state[:, :, 19] = .4*x[:, 19:20] + .7*z['v'][:, :1] + .03*np.arange(8)
        return state

    def residual(self, x, v):
        r = v.copy()
        r[:, 0] -= .2*x[:, 19]
        return r

    def equations(self, x, z, future, scaled):
        r = self.residual(x, z['v'])
        r[:, 0] += .15*future['v'][:, 0].reshape(-1, 8).mean(1)
        return r if scaled else 2.*r


def announcement(j):
    states, choices = [], []
    for i in range(5):
        n = 8**i
        x = np.full((n, 27+int(i == j+1)), 4.+i)
        v = np.full((n, 32+int(i == j)), .09)
        x[:, 19] += .01*np.arange(n)
        if i == j:
            v[:, 32] = 6.
        if i == j+1:
            x[:, 27] = 7.
        states.append(x)
        choices.append(v)
    lower = states[j].copy()
    lower[:, 3] -= .33
    return states, choices, lower


class RevokeTests(unittest.TestCase):
    def test_seed_and_original_state_law(self):
        for j in (1, 2):
            with self.subTest(target=j):
                t = PlainTree()
                X, V, lower = announcement(j)
                p = revoke.Revoke(t, X, V, j, lower)
                self.assertIs(p.inner, t)
                self.assertIs(p.m, t.m)
                self.assertEqual(p.j, j)
                np.testing.assert_array_equal(p.start, X[j])
                np.testing.assert_array_equal(p.lower, lower)
                x, v = p.init(4-j, p.seed)
                np.testing.assert_array_equal(x[0], X[j])
                for i, (state, control) in enumerate(zip(x, v, strict=True)):
                    self.assertEqual(state.shape, (8**(j+i), 27))
                    np.testing.assert_array_equal(control, V[j+i][:, :32])
                    self.assertFalse(np.shares_memory(control, V[j+i]))
                    if i < 4-j:
                        expected = .4*state[:, 19:20] + .7*control[:, :1] + .03*np.arange(8)
                        np.testing.assert_array_equal(x[i+1][:, 19], expected.ravel())
                self.assertNotEqual(x[1][0, 19], X[j+1][0, 19])
                self.assertEqual(set(p.allocation(x[0], v[0])), {'v'})
                self.assertFalse(np.shares_memory(x[0], p.start))
                self.assertFalse(np.shares_memory(p.start, X[j]))
                self.assertFalse(np.shares_memory(p.lower, lower))
                np.testing.assert_array_equal(t.s, np.full(27, -32.))

    def test_attempt_uses_the_original_schur_and_measure(self):
        t = PlainTree()
        j = 2
        X, V, lower = announcement(j)
        p = revoke.Revoke(t, X, V, j, lower)
        initial = p.measure(*p.init(4-j, p.seed))
        self.assertGreater(initial['limit'], .1)
        with (patch.object(solve, 'save', return_value='synthetic') as save,
              patch.object(solve, 'write_json') as write,
              redirect_stdout(StringIO())):
            solve.attempt(p, Path('synthetic-output'), 4-j)
        folder, x, v = save.call_args.args
        self.assertEqual(folder, Path('synthetic-output'))
        self.assertEqual(write.call_args.args[0], folder/'trial.json')
        self.assertEqual(write.call_args.args[1]['sha'], 'synthetic')
        self.assertEqual(p.trace[0], dict(alpha=0., **initial))
        solve.check_trace(p.trace, 4-j)
        self.assertEqual(len(p.trace), 2)
        self.assertEqual(p.trace[-1]['alpha'], 1.)
        self.assertLess(p.measure(x, v)['limit'], 2.e-13)
        np.testing.assert_array_equal(x[0], p.start)
        np.testing.assert_array_equal(t.s, np.full(27, -32.))
        self.assertEqual(t.trace, ['original'])

    def test_rejects_unmatched_target_and_changed_horizon(self):
        t = PlainTree()
        X, V, lower = announcement(2)
        with self.assertRaises(ValueError):
            revoke.Revoke(t, X, V, 1, lower)
        with self.assertRaisesRegex(ValueError, 'lower state'):
            revoke.Revoke(t, X, V, 2, lower[:-1])
        p = revoke.Revoke(t, X, V, 2, lower)
        with self.assertRaisesRegex(ValueError, 'terminal date'):
            p.init(1, p.seed[:2])
        with self.assertRaisesRegex(ValueError, 'original controls'):
            p.init(2, V[2:])


if __name__ == '__main__':
    unittest.main()
