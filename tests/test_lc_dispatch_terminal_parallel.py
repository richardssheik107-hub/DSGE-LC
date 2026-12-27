from contextlib import ExitStack
from pathlib import Path
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_terminal_parallel as subject


class Toy(subject.parallel.live_tree.Tree):
    ns, nu = 27, 32
    ix, mode, closure, lam, extra = 1, 'near', 'worker', 1., False
    consumption = 9

    def __init__(self):
        self.fixed = np.delete(np.arange(26), [3, 4, 7])
        self.m = SimpleNamespace(e=.25, late=.25, u=1., pickup_r=.09375, flex_k=1.,
                                 title_excluded=0., c0=SimpleNamespace(output=2.),
                                 p=SimpleNamespace(beta=.99, debt_floors=(-.5, -.5, -.5)))
        self.residual = MethodType(subject.live_credit.residual, self)
        self.equations = MethodType(subject.live_credit.equations, self)

    def allocation(self, x, v):
        slack = 1.5*v[:, 10] + x[:, 0]
        debt = np.zeros((len(x), 4), dtype=np.result_type(x, v))
        debt[:, 0] = -.5 + 2.*slack
        debt[:, 2] = 5.
        return dict(next_bonds=debt, control=v)

    def inner(self, x, v, child=None, scaled=True):
        return v.copy() if child is None else v + 2.

    def move(self, x, current):
        y = np.repeat(x[:, None], 8, axis=1)
        y[:, :, 0] += .01*current['control'][:, 10, None]
        return y

    def unconstrained(self, x, z, future, scaled):
        return z['control'] + .02*future['control'].reshape(len(x), 8, 32).mean(1)


def initialize_toy(base, arm, signature, depth, name):
    with ExitStack() as worker:
        t = Toy()
        worker.enter_context(subject.terminal(t))
        subject._attach(worker, t, depth, name)


class TerminalParallelTests(unittest.TestCase):
    def test_only_terminal_row_ten_changes_in_real_and_complex_arithmetic(self):
        t = Toy()
        residual, equations = t.residual, t.equations
        x, v = np.zeros((2, 27), complex), np.zeros((2, 32), complex)
        x[:, 0] = [-.125+2.e-5j, .5+3.e-5j]
        v[:, 10] = [.0625+4.e-5j, .0625+5.e-5j]
        for scaled in (False, True):
            with self.subTest(scaled=scaled), subject.terminal(t):
                old = residual(x, v, None, scaled)
                got = t.residual(x, v, None, scaled)
                np.testing.assert_array_equal(np.delete(got, 10, axis=1), np.delete(old, 10, axis=1))
                np.testing.assert_allclose(got[:, 10], [-.03125+8.e-5j, .0625+5.e-5j],
                                           atol=1.e-14, rtol=0.)
                np.testing.assert_array_equal(t.residual(x, v, v, scaled), residual(x, v, v, scaled))
                self.assertIs(t.equations, equations)
        self.assertIs(t.residual, residual)

    def test_binding_leaf_schur_derivative_uses_worker_slack(self):
        t = Toy()
        x, v = np.zeros((2, 27)), np.zeros((2, 32))
        x[:, 0] = [-.125, .5]
        v[:, 10] = .0625
        old_g, old_H = t.block(x, v, None)
        with subject.terminal(t):
            g, H = t.block(x, v, None)
            self.assertAlmostEqual(g[0, 10], .03125/1.5, places=14)
            self.assertAlmostEqual(H[0, 10, 0], -1./1.5, places=14)
            np.testing.assert_array_equal(g[1], old_g[1])
            np.testing.assert_array_equal(H[1], old_H[1])
        with self.assertRaisesRegex(RuntimeError, 'synthetic error'):
            with subject.terminal(t):
                raise RuntimeError('synthetic error')
        self.assertIs(t.residual.__func__, subject.live_credit.residual)

    def test_spawned_schur_matches_serial_with_the_projected_terminal(self):
        t, depth = Toy(), 3
        x = [np.zeros((8**j, t.ns)) for j in range(depth+1)]
        v = [np.full((8**j, t.nu), .0625) for j in range(depth+1)]
        x[-1][::2, 0] = -.125
        x[-1][1::2, 0] = .5
        with (patch.object(subject.parallel, 'DEPTH', depth),
              patch.object(subject.parallel, '_signature', return_value=()),
              patch.object(subject, '_initialize', initialize_toy)):
            with subject.terminal(t), subject.parallel._single_thread():
                serial = t.eliminate(x, v)
                with subject.installed(t, Path('.'), 'both', 2) as counts:
                    self.assertEqual(counts['shared_bytes'], 0)
                    got = t.eliminate(x, v)
                    for a, b in zip(got, serial, strict=True):
                        subject.parallel.speed.same(a, b)
                    self.assertEqual((counts['updates'], counts['workers'], counts['parity_blocks']), (1, 2, 6))
                    self.assertGreater(counts['shared_bytes'], 0)
                    del a, got
                self.assertNotIn('eliminate', vars(t))
