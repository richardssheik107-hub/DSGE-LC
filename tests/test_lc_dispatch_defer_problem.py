from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scripts.lc_evidence import (dispatch_defer_problem as problem, dispatch_model, live_credit,
                                 live_endogenous_leaf, live_quota)
from tests.test_lc_delivery_leaf_fast import tree as synthetic_tree


def kkt_inputs():
    p = SimpleNamespace(beta=.96, gamma=(1., 1., 2., 1.), alpha_c=.25)
    m = SimpleNamespace(p=p, e=.25, late=.25, qref=2., pref=4.)
    x = np.zeros((5, 27))
    x[:, 5] = 4.
    cons = np.linspace(.8, 1.2, len(x))
    next_cons = np.arange(8)/20. + cons[:, None]
    next_value = np.arange(8)/25. + .1
    value = [sum(.96*(c/d)**2*s/8 for d, s in zip(row, next_value, strict=True))
             for c, row in zip(cons, next_cons, strict=True)]

    def allocation(c, surplus):
        rows = np.ones((len(c), 4))
        rows[:, 2] = c
        return dict(pb=np.full(len(c), 4.), yb=np.ones(len(c)), picked=np.ones(len(c)),
                    point_price=1.-surplus, consumption=rows)

    z = allocation(cons, np.array(value)+[.8, 0., -.8, .6, 0.])
    z['defer'] = np.array([0., .75, 2.25, .25, 2.5])
    f = allocation(next_cons.ravel(), np.tile(next_value, len(x)))
    return m, x, z, f, np.full(8, .125)


def factory():
    original = synthetic_tree()
    t = object.__new__(live_quota.Quota)
    vars(t).update(vars(original))
    t.adjust, t.id, t.lam = 1., 6, 1.
    t.mode, t.volume, t.unit = 'near', .2, .1
    t.prob = np.full(8, .125)
    t.place = 3+list(t.fixed).index(17)
    t.inner = MethodType(live_endogenous_leaf.conditional, t)
    t.residual = MethodType(live_credit.residual, t)
    t.unconstrained = t.equations
    t.equations = MethodType(live_credit.equations, t)
    t.s = t.center.copy()
    t.s[3] = t.m.p.shock_scales[3]
    return t


def original_four(t):
    x, v = [t.s[None].copy()], []
    for level in range(5):
        a = x[-1]
        b = t.start(a)
        b[:, 0] += .001*np.sin(np.arange(len(a))+level)
        v.append(b)
        if level < 4:
            x.append(t.move(a, t.allocation(a, b)).reshape(-1, 27))
    return x, v


class DeferralProblemTests(unittest.TestCase):
    def test_kkt_raw_and_scaled_amount_and_price_faces(self):
        m, x, z, f, weights = kkt_inputs()
        for scaled, expected in [(False, [0., 0., 0., .25, .25]),
                                 (True, [0., 0., 0., .125, .125])]:
            with self.subTest(scaled=scaled):
                assert_allclose(problem.kkt(m, x, z, f, weights, scaled), expected, atol=1.e-14, rtol=0.)
                twins = {k:np.repeat(v, 2, axis=0) for k, v in f.items()}
                assert_allclose(problem.kkt(m, x, z, twins, np.full(16, .0625), scaled),
                                expected, atol=1.e-14, rtol=0.)

    def test_kkt_complex_step_keeps_the_chosen_face_derivative(self):
        m, x, z, f, weights = kkt_inputs()
        h = 1.e-23
        x = x.astype(complex)
        x[:, 5] += .4j*h
        z['defer'] = z['defer']+.7j*h
        z['point_price'] = z['point_price']-.3j*h
        f['point_price'] = f['point_price']+.04j*h
        discounts = sum(.96*(z['consumption'][1, 2]/c)**2/8 for c in f['consumption'][8:16, 2])
        raw = np.array([.7, .3+.04*discounts, .7-.75*.75*.4])
        for scaled, divisor in [(False, [1., 1., 1.]), (True, [2., 4., 2.])]:
            result = problem.kkt(m, x, z, f, weights, scaled)
            assert_allclose(result[:3].imag/h, raw/divisor, atol=1.e-14, rtol=0.)

    def test_zero_deferral_nests_original_books_and_equations(self):
        t = factory()
        with dispatch_model.installed(t, 'both'):
            x, v = original_four(t)
            for j in (1, 2):
                with self.subTest(target_layer=j):
                    forest = problem.Forest(t, x, v, j)
                    X, V = forest.init(4-j, forest.seed)
                    self.assertEqual((X[0].shape[1], V[0].shape[1], X[1].shape[1]), (27, 33, 28))
                    assert_array_equal(X[1][:, 27], 0.)
                    books, baseline = [], []
                    for d, (a, b) in enumerate(zip(X, V, strict=True)):
                        assert_allclose(a[:, :27], x[j+d], atol=1.e-12, rtol=0.)
                        assert_array_equal(b[:, :32], v[j+d])
                        actual = forest.allocation(a, b)
                        old = t.allocation(x[j+d], v[j+d])
                        for key, value in old.items():
                            assert_allclose(actual[key], value, atol=1.e-12, rtol=0., err_msg=key)
                        self.assertEqual('option' in actual, d == 0)
                        books.append(actual)
                        baseline.append(old)
                    for d in range(len(X)-1):
                        for scaled in (False, True):
                            actual = forest.equations(X[d], books[d], books[d+1], scaled)
                            old = t.equations(x[j+d], baseline[d], baseline[d+1], scaled)
                            self.assertEqual(actual.shape[1], 33 if d == 0 else 32)
                            assert_allclose(actual[:, :32], old, atol=1.e-12, rtol=0.)

    def test_contract_books_keep_dated_l_and_actual_pickup_separate(self):
        t = factory()
        with dispatch_model.installed(t, 'both'):
            x, v = original_four(t)
            forest = problem.Forest(t, x, v, 1)
            state, control = forest.start.copy(), forest.seed[0].copy()
            control[:, 32] = np.linspace(.001, .01, len(control))
            move = control[:, 32]*t.m.qref
            old = t.allocation(state, control[:, :32])
            original_recover = type(t.m).recover
            with (patch.object(type(t.m), 'recover', autospec=True, side_effect=original_recover) as recover,
                  patch.object(problem.model, 'adapt', wraps=problem.model.adapt) as adapt):
                root = forest.allocation(state, control)
            recover.assert_called_once()
            adapt.assert_called_once()
            proxy = recover.call_args.args[1]
            assert_allclose(proxy[:, 19], state[:, 19]-move/.75, atol=1.e-12, rtol=0.)
            assert_array_equal(adapt.call_args.args[1], state)
            assert_array_equal(root['due'], state[:, 19])
            assert_array_equal(root['due_next'], old['due_next'])
            assert_allclose(root['picked'], old['picked']-move, atol=1.e-12, rtol=0.)
            for key in ('held', 'held_old', 'client', 'earmarked'):
                assert_allclose(root[key], old[key], atol=1.e-12, rtol=0.)

            y = forest.move(state, root)
            assert_array_equal(y[:, :, 27], np.broadcast_to(move[:, None], y.shape[:2]))
            assert_allclose(y[:, :, 19], np.broadcast_to(old['due_next'][:, None], y.shape[:2]),
                            atol=1.e-12, rtol=0.)
            first = y.reshape(-1, 28)
            inherited = forest.allocation(first, forest.seed[1])
            baseline = t.allocation(first[:, :27], forest.seed[1])
            assert_array_equal(inherited['due'], first[:, 19])
            assert_array_equal(inherited['defer'], 0.)
            assert_allclose(inherited['picked']-baseline['picked'], first[:, 27], atol=1.e-12, rtol=0.)
            assert_allclose(inherited['gate_out'], inherited['ds']+inherited['picked'], atol=1.e-12, rtol=0.)
            self.assertEqual(forest.move(first, inherited).shape[-1], 27)

            expanded = t.m.successors(state, root).reshape(-1, 27)
            full_state = np.column_stack((expanded, np.repeat(move, 16)))
            full_book = forest.allocation(full_state, np.repeat(forest.seed[1], 2, axis=0))
            for scaled in (False, True):
                direct = t.equations(state, root, inherited, scaled)
                folded = forest.equations(state, root, inherited, scaled)
                full = forest.equations(state, root, full_book, scaled, full=True)
                assert_allclose(folded[:, :32], direct, atol=1.e-12, rtol=0.)
                assert_allclose(full, folded, atol=1.e-12, rtol=0.)

    def test_complex_postponement_and_reversal_do_not_differentiate_booked_l(self):
        t = factory()
        h = 1.e-23
        with dispatch_model.installed(t, 'both'):
            x, v = original_four(t)
            forest = problem.Forest(t, x, v, 1)
            state = forest.start.astype(complex)
            move = forest.seed[0].astype(complex)
            move[:, 32] = .007 + 1j*h
            root = forest.allocation(state, move)
            assert_array_equal(root['due'].imag, 0.)
            assert_allclose(root['picked'].imag/h, -t.m.qref, atol=1.e-14, rtol=0.)
            y = forest.move(state, root)
            assert_allclose(y[:, :, 27].imag/h, t.m.qref, atol=1.e-14, rtol=0.)
            first = y.real.reshape(-1, 28).astype(complex)
            first[:, 27] += 1j*h
            restored = forest.allocation(first, forest.seed[1].astype(complex))
            assert_array_equal(restored['due'].imag, 0.)
            assert_allclose(restored['picked'].imag/h, 1., atol=1.e-14, rtol=0.)
