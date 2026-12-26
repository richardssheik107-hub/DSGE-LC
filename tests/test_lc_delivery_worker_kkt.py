"""Synthetic row, scoped-installation and canonical Schur checks for #573."""
from contextlib import redirect_stdout
from io import StringIO
from types import MethodType, SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scripts.lc_evidence import delivery_worker_kkt as m, live_continuation


class Toy(live_continuation.Continuation):
    """Linear controls on each face, with the actual #441 method dispatch."""

    ns, nu, lam, extra, closure, consumption = 27, 32, 1., False, 'worker', 9
    fixed = np.delete(np.arange(26), [3, 4, 7])
    id, adjust = 6, 1.
    prob = np.full(8, 1/8)

    def __init__(self):
        self.m = SimpleNamespace(npositive=24, c0=SimpleNamespace(output=2.4, wage=1.),
                                 p=SimpleNamespace(beta=.94, debt_floors=(-.5, -.5, -.5)))
        self.center = np.zeros(27)
        self.center[0] = -.13
        self.state = self.build_states
        self.unconstrained = self.smooth
        self.inner = self.boundary
        self.equations = MethodType(m.dynamic.equations, self)
        self.residual = MethodType(m.dynamic.residual, self)

    def allocation(self, x, v):
        w = self.m.p.debt_floors[0] + 1.3*v[:,6]+2.*v[:,10]-.28*x[:,0]-.2
        bonds = np.column_stack([w, np.zeros(len(v)), 3.+v[:,8], np.zeros(len(v))])
        return dict(controls=v, next_bonds=bonds)

    def move(self, x, z):
        u = z['controls']
        y = np.repeat(x[:, None, :], 8, axis=1)
        y[:, :, 0] = (.2*x[:,0]+.08*u[:,6]+.12*u[:,1])[:, None]+np.linspace(-.3, .3, 8)
        y[:, :, 11] = z['next_bonds'][:,0,None]
        return y

    def smooth(self, x, z, future, scaled):
        u = z['controls']
        a = u-.02*x[:,0,None]
        children = future['controls'].reshape(len(x), 8, self.nu)
        a[:,6] = u[:,6]+.05*x[:,0]+.19*children[:,:,10].mean(1)+.17
        a[:,10] = u[:,10]-.1*children[:,:,10].mean(1)
        if not scaled:
            a[:,6:9] *= self.m.p.beta
        return a

    def boundary(self, x, v, child=None, scaled=True):
        if child is not None:
            return m.live_tree.Tree.residual(self, x, v, child, scaled)
        base = v-.02*x[:,0,None]
        base[:,10] = v[:,10]-(.23+.03*x[:,0])
        return base

    def build_states(self, v):
        return m.live_tree.Tree.state(self, v)


def fixture(t, parent_binding=True):
    v = [np.zeros((1, 32)), np.zeros((8, 32))]
    v[0][0,6] = .2
    v[0][0,10] = -.4 if parent_binding else .85
    v[1][:,10] = .4
    v[1][:4,6] = -.55
    return t.state(v), v


def finite_central(f, x, h=1.e-6):
    basis = np.eye(len(x))*h
    return np.column_stack([(f(x+row)-f(x-row))/(2*h) for row in basis])


class WorkerKKTTest(unittest.TestCase):
    def test_dynamic_sign_scale_and_unmodified_other_rows(self):
        for bind in (True, False):
            with self.subTest(binding=bind):
                t = Toy()
                x, v = fixture(t, bind)
                z = t.allocation(x[0], v[0])
                future = t.allocation(x[1], v[1])
                old_raw = t.equations(x[0], z, future, False)
                old_scaled = t.equations(x[0], z, future, True)
                room = m.slack(t, z)
                self.assertEqual(bool((room/t.m.c0.output < old_scaled[:,6]).all()), bind)
                with m.installed(t):
                    raw = t.equations(x[0], z, future, False)
                    scaled = t.equations(x[0], z, future, True)
                    self.assertAlmostEqual(raw[0,6], room[0] if bind else old_raw[0,6])
                    self.assertAlmostEqual(scaled[0,6], min(room[0]/t.m.c0.output, old_scaled[0,6]))
                    self.assertAlmostEqual(old_scaled[0,6]*t.m.p.beta, old_raw[0,6])
                    assert_array_equal(np.delete(raw, 6, 1), np.delete(old_raw, 6, 1))
                    assert_array_equal(np.delete(scaled, 6, 1), np.delete(old_scaled, 6, 1))
                    assert_array_equal(t.residual(x[0], v[0], v[1], False), raw)

    def test_leaf_f_log_target_and_cash_slack(self):
        t = Toy()
        x, v = fixture(t)
        old = t.residual(x[1], v[1])
        scaled_slack = m.slack(t, t.allocation(x[1], v[1]))/t.m.c0.output
        self.assertTrue((scaled_slack[:4] < old[:4,10]).all())
        self.assertTrue((scaled_slack[4:] > old[4:,10]).all())
        with m.installed(t):
            result = t.residual(x[1], v[1])
            assert_array_equal(result[:,10], np.minimum(scaled_slack, old[:,10]))
            assert_array_equal(result[:,10], t.residual(x[1], v[1], None, False)[:,10])
            assert_array_equal(np.delete(result, 10, 1), np.delete(old, 10, 1))

    def test_complex_step_schur_matches_dense_finite_difference(self):
        for bind in (True, False):
            with self.subTest(binding=bind):
                t = Toy()
                x, v = fixture(t, bind)
                u = np.concatenate([w.ravel() for w in v])
                root = x[0].ravel()
                shock = np.zeros(t.ns)
                shock[0] = .17
                shock[11] = -.03

                def residual(trial, state):
                    high = state[None, :]
                    w = [trial[:32].reshape(1, 32), trial[32:].reshape(8, 32)]
                    low = t.move(high, t.allocation(high, w[0])).reshape(8, t.ns)
                    return np.r_[t.residual(high, w[0], w[1]).ravel(), t.residual(low, w[1]).ravel()]

                h = 1.e-6
                with m.installed(t):
                    (g0, H0), (g1, H1) = t.eliminate(x, v)
                    jac = finite_central(lambda w: residual(w, root), u, h)
                    carry = (residual(u, root+h*shock)-residual(u, root-h*shock))/(2*h)
                    expected = np.linalg.solve(jac, -(residual(u, root)+carry))
                    d0 = g0 + H0 @ shock

                    def advance(a):
                        s = x[0]+a*shock
                        return t.move(s, t.allocation(s, v[0]+a*d0)).reshape(8, t.ns)

                    dstate = (advance(h)-advance(-h))/(2*h)
                    d1 = g1+np.einsum('nas,ns->na', H1, dstate)
                    assert_allclose(np.r_[d0.ravel(), d1.ravel()], expected, atol=1.e-9, rtol=0.)

    def test_correct_reaches_the_binding_worker_solution_from_either_face(self):
        for begin_bound in (True, False):
            with self.subTest(begin_bound=begin_bound):
                t = Toy()
                _, seed = fixture(t, begin_bound)
                with m.installed(t), redirect_stdout(StringIO()):
                    x, v = t.correct(1, seed)
                    self.assertLess(t.measure(x, v)['limit'], 1.e-10)
                    z = t.allocation(x[0], v[0])
                    f = t.allocation(x[1], v[1])
                    self.assertAlmostEqual(m.slack(t, z)[0], 0., places=11)
                    self.assertGreater(t.smooth(x[0], z, f, False)[0,6], .1)

    def test_floor_equality_keeps_old_complex_direction(self):
        t = Toy()
        z = dict(next_bonds=np.array([[-.5+9j, 0, 3, 0]], dtype=complex),
                 controls=np.zeros((1, 32), dtype=complex))
        z['controls'][0,6] = -.17+2j
        future = dict(controls=np.zeros((8, 32), dtype=complex))
        with m.installed(t):
            r = t.equations(np.zeros((1, 27)), z, future, True)
        self.assertEqual(r[0,6], 2j)
        self.assertEqual(m.terminal.project(np.array([9j]), np.array([2j]), 2.4)[0], 2j)

    def test_restores_instance_after_exception_rejects_accelerated_block(self):
        t = Toy()
        old_eq, old_res = t.equations, t.residual
        with self.assertRaisesRegex(RuntimeError, 'stop'):
            with m.installed(t):
                self.assertIsNot(t.equations, old_eq)
                with self.assertRaisesRegex(ValueError, 'Original #441 equilibrium equations'):
                    with m.installed(t):
                        self.fail('Nested KKT blocks are not supported')
                raise RuntimeError('stop')
        self.assertIs(t.equations, old_eq)
        self.assertIs(t.residual, old_res)
        t.block = lambda *_: ()
        with self.assertRaisesRegex(ValueError, 'canonical Schur block'):
            with m.installed(t):
                self.fail('Cannot enter a stale accelerated block')
