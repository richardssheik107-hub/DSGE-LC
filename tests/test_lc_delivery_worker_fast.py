"""Exact synthetic worker-leaf parity and scoped acceleration tests."""
from types import MethodType
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_worker_fast as fast
from tests.test_lc_delivery_leaf_fast import complex_frame, tree


def worker_tree():
    t = tree()
    t.lam = 1.
    t.prob = np.full(8, 1/8)
    t.original_residual = t.__class__.residual.__get__(t)
    t.unconstrained = t.equations
    t.equations = MethodType(fast.kkt.dynamic.equations, t)
    return t


def block_rows(t, n=8, all_faces=False):
    rng = np.random.default_rng(815+n)
    x = np.tile(t.center, (n, 1))
    x[:, :4] += rng.normal(0., .02, (n, 4))
    x[:, 14:16] += rng.normal(0., .05, (n, 2))
    x[:, 18] = np.linspace(0., .12, n)
    v = t.start(x)+rng.normal(0., .004, (n, 32))
    if all_faces:
        x[::2, 13] = t.m.p.debt_floors[2]-1.
        v[::2, 17] = np.log(t.m.qref/t.m.positive_anchor[17])-.01
        v[::2, 26:] = 1.
        v[1::2, 26:] = 0.
    z = t.allocation(x, v)
    desired = np.where(np.arange(n)%2 == 0, -.5, .5)
    x[:,11] += (desired-fast.kkt.slack(t, z))*z['bond_price']
    return x, v


def full_tree(t):
    root = t.center[None, :].copy()
    first = t.start(root)
    children = t.move(root, t.allocation(root, first)).reshape(-1, t.ns)
    later = t.start(children)
    return [root, children], [first, later]


class WorkerFastTest(unittest.TestCase):
    def test_worker_real_and_all_complex_directions_bitwise(self):
        t = worker_tree()
        for n in (2, 9, 84):
            x, v = block_rows(t, n, all_faces=True)
            z = t.allocation(x, v)
            worker = fast.kkt.slack(t, z)
            d = z['next_bonds'][:, 2]-t.m.p.debt_floors[2]
            old = t.residual(x, v)
            self.assertTrue((worker[::2]/t.m.c0.output < old[::2,10]).all())
            self.assertTrue((worker[1::2]/t.m.c0.output > old[1::2,10]).all())
            self.assertTrue((d[::2] < 0.).all() and (d[1::2] > 0.).all())
            self.assertTrue((z['inv'][::2] < 0.).all())
            with fast.kkt.installed(t):
                for a, b in ((x, v), complex_frame(x, v)):
                    before = a.copy(), b.copy()
                    expect = t.residual(a, b)
                    given = fast.leaf(t, a, b)
                    fast.parity.same((given,), (expect,))
                    fast.parity.same((a, b), before)

    def test_uses_same_actual_allocation_for_worker_slack(self):
        t = worker_tree()
        x, v = block_rows(t, 4)
        with fast.kkt.installed(t):
            for a, b in ((x, v), complex_frame(x, v)):
                with patch.object(t, 'allocation', wraps=t.allocation) as call:
                    fast.leaf(t, a, b)
                    self.assertEqual(call.call_count, 1)

    def test_binding_and_interior_leaf_schur_blocks_match_bitwise(self):
        t = worker_tree()
        x, v = block_rows(t)
        with fast.kkt.installed(t):
            for row in (slice(None, None, 2), slice(1, None, 2)):
                expect = t.block(x[row], v[row], None)
                fast.parity.same(fast.leaf_block(t, x[row], v[row]), expect)

    def test_scoped_elimination_all_coefficients_and_dynamic_delegate(self):
        t = worker_tree()
        x, v = full_tree(t)
        block, original = t.block, t.eliminate
        with fast.kkt.installed(t):
            ordinary = t.eliminate(x, v)
            eq, residual = t.equations, t.residual
            with fast.accelerated(t) as counts:
                self.assertEqual(t.block, block)
                for _ in range(2):
                    rerouted = t.eliminate(x, v)
                    for a, b in zip(ordinary, rerouted, strict=True):
                        fast.parity.same(a, b)
                    self.assertEqual(t.block, block)
                    self.assertIs(t.equations, eq)
                    self.assertIs(t.residual, residual)
                self.assertEqual(counts, dict(blocks=2, checked=2, parents=2))
            self.assertEqual(t.eliminate, original)
            self.assertEqual(t.block, block)

    def test_failure_and_unsupported_scopes_restore_methods(self):
        t = worker_tree()
        x, v = full_tree(t)
        block, original = t.block, t.eliminate
        with self.assertRaisesRegex(ValueError, 'worker equations first'):
            with fast.accelerated(t):
                self.fail('Not a #573 tree')
        with fast.kkt.installed(t):
            with fast.parity.accelerated(t):
                with self.assertRaisesRegex(ValueError, 'without any acceleration'):
                    with fast.accelerated(t):
                        self.fail('Stacked terminal acceleration')
            with fast.accelerated(t):
                with patch.object(fast.parity, 'same', side_effect=ValueError('disagreement')):
                    with self.assertRaisesRegex(ValueError, 'disagreement'):
                        t.eliminate(x, v)
                self.assertEqual(t.block, block)
                self.assertNotEqual(t.eliminate, original)
            self.assertEqual(t.eliminate, original)
            self.assertEqual(t.block, block)
