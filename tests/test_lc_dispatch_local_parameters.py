"""#735. Synthetic BOTH opening, hold the signed policy and state units fixed."""
from math import exp
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_local_parameters as local, dispatch_model, live_quota
from tests.test_lc_dispatch_defer_problem import factory


class ParameterTests(unittest.TestCase):
    def setUp(self):
        t = self.t = factory()
        t.ix = 1
        self.enterContext(dispatch_model.installed(t, 'both'))
        self.m = t.m
        self.b = self.m.base_model
        x = self.x = t.s.copy()
        x[0], x[1], x[23], x[24] = .032, -.02, .01, -.005
        x[18] = .04
        self.v = t.start(x[None])
        self.v[0, [0, 19]] += [.002, -.001]
        self.z = t.allocation(x[None], self.v)

    def test_log_coordinates_and_unchanged_boundary(self):
        t, b = self.t, self.b
        base = local.values(t)
        self.assertEqual(tuple(base), ('adjustment_q', 'k', 'chi', 'storage_linear', 'pickup_r',
                                       'demand_rho', 'ore_sigma', 'gamma_F'))
        self.assertTrue(all(type(a) is float for a in base.values()))
        old = [vars(obj).copy() for obj in (t, self.m, b)]
        frozen = local._fixed(t)
        for name in local.NAMES:
            for step in local.STEPS:
                with self.subTest(name=name, step=step):
                    with local.shift(t, name, step, self.x) as op:
                        self.assertFalse(np.shares_memory(op, self.x))
                        np.testing.assert_array_equal(t.s, op)
                        if name != 'pickup_r' or step == 0:
                            np.testing.assert_array_equal(op, self.x)
                        self.assertEqual(local.values(t), {**base, name: base[name]*exp(step)})
                        self.assertEqual(local._fixed(t), frozen)
                    for obj, prior in zip((t, self.m, b), old, strict=True):
                        self.assertEqual(vars(obj).keys(), prior.keys())
                        self.assertTrue(all(vars(obj)[k] is value for k, value in prior.items()))

    def test_pickup_reallocates_only_free_opening(self):
        t, x, m = self.t, self.x.copy(), self.m
        x[19] *= 1.02  # Two genuinely distinct inherited order cohorts.
        older = (x[19]-.75*x[5])/.25
        original = x[18]+.25*x[19]/.99+m.pickup_r*older
        with local.shift(t, 'pickup_r', .001, x) as opening:
            np.testing.assert_array_equal(np.delete(opening, 18), np.delete(x, 18))
            r = m.pickup_r
            self.assertAlmostEqual(opening[18]+.25*x[19]/.99+r*older, original)
            z = t.allocation(opening[None], self.v)
            self.assertAlmostEqual(z['picked'][0], (.75-r)*x[5]+(.25+.99*r)*older)
            self.assertAlmostEqual(z['held_old'][0], r*older)
            self.assertAlmostEqual(z['plant_stock'][0], .99*original+z['q'][0]-z['gate_out'][0])

    def test_storage_changes_both_cached_reserve_and_held_charges(self):
        with local.shift(self.t, 'storage_linear', -.0005, self.x) as op:
            z = self.t.allocation(op[None], self.v)
            delta = .02*(exp(-.0005)-1.)
            self.assertEqual(self.b.charge_store, self.m.p.storage_linear)
            self.assertAlmostEqual((z['advance_price']-self.z['advance_price'])[0], delta)
            self.assertAlmostEqual((z['dispatch_bill']-self.z['dispatch_bill'])[0], delta*z['held'][0])
            total = z['plant_stock'][0]*delta
            self.assertAlmostEqual((self.z['raw_bond_sum']-z['raw_bond_sum'])[0]*z['bond_price'][0], total)

    def test_cost_and_activation_coefficients_reach_recovery(self):
        for name in ('adjustment_q', 'k', 'chi'):
            with local.shift(self.t, name, .001, self.x) as op:
                z = self.t.allocation(op[None], self.v)
                self.assertNotEqual(z['raw_bond_sum'][0], self.z['raw_bond_sum'][0])
                if name == 'chi':
                    self.assertAlmostEqual(z['change_sc'][0]/self.z['change_sc'][0], exp(.001))

    def test_ore_scale_preserves_initial_shock_and_only_changes_future_cost(self):
        m = self.m
        original = m.successors(self.x[None], self.z)
        sigma = m.p.shock_scales[1]
        with local.shift(self.t, 'ore_sigma', .001, self.x) as op:
            self.assertEqual(m.p.shock_scales[1], m.primitive[1])
            np.testing.assert_array_equal(op, self.x)
            change = m.successors(op[None], self.z)-original
            expected = np.zeros_like(change)
            expected[0, :, 1] = m.eps[:, 1]*sigma*(exp(.001)-1.)
            np.testing.assert_allclose(change, expected, atol=1.e-14)

    def test_rho_preserves_inherited_news_and_updates_next_known_component(self):
        m = self.m
        original = m.successors(self.x[None], self.z)
        rho = m.p.shock_persistence[0]
        with local.shift(self.t, 'demand_rho', -.001, self.x) as op:
            change = m.successors(op[None], self.z)-original
            expected = np.zeros_like(change)
            expected[:, :, [0, 23]] = self.x[0]*rho*(exp(-.001)-1.)
            np.testing.assert_allclose(change, expected, atol=1.e-14)
            self.assertEqual(m.link, 0.)

    def test_gamma_only_changes_financial_valuation(self):
        child = dict(spot=np.array([.8, 1.2]), consumption=np.array([[1., 1., 1., .9],
                                                                   [1., 1., 1., 1.1]]))
        base = live_quota.values(self.m, self.z, child)
        with local.shift(self.t, 'gamma_F', .0005, self.x) as op:
            z = self.t.allocation(op[None], self.v)
            shifted = live_quota.values(self.m, z, child)
            np.testing.assert_array_equal(shifted[:, :2], base[:, :2])
            self.assertLess(shifted[0, 2], base[0, 2])
            np.testing.assert_array_equal(z['next_bonds'], self.z['next_bonds'])

    def test_fails_closed_and_restores_on_exceptions(self):
        t, b = self.t, self.b
        p, state = b.p, t.s
        for name, step in [('undefined', 0.), ('ore_sigma', .002), ('k', True), ('k', float('nan'))]:
            with self.assertRaises(ValueError), local.shift(t, name, step, self.x):
                self.fail('Invalid step or name accepted')
        with self.assertRaises(RuntimeError), local.shift(t, 'ore_sigma', -.001, self.x):
            with self.assertRaises(ValueError), local.shift(t, 'k', 0., self.x):
                self.fail('Nested mutation')
            t.s[:] = -1.
            raise RuntimeError('cancel')
        self.assertIs(t.s, state)
        self.assertIs(b.p, p)
        self.assertEqual(b.primitive[1], p.shock_scales[1])
        empty = self.x.copy()
        empty[18] = 0.
        with self.assertRaises(ValueError), local.shift(t, 'pickup_r', .001, empty):
            self.fail('Infeasible stock')
        self.assertEqual(t.m.pickup_r, .09375)
        self.assertNotIn('_local_dispatch_shift', vars(b))

    def test_missing_installation_or_shadowed_parameter(self):
        other = factory()
        with self.assertRaises(ValueError), local.shift(other, 'k', .001, self.x):
            self.fail('Missing BOTH')
        with dispatch_model.installed(other, 'pickup'):
            with self.assertRaises(ValueError), local.shift(other, 'k', .001, self.x):
                self.fail('Wrong arm')
        self.m.k = self.b.k
        try:
            with self.assertRaises(ValueError), local.shift(self.t, 'k', .001, self.x):
                self.fail('Shadowed plant setting')
        finally:
            vars(self.m).pop('k')


if __name__ == '__main__':
    unittest.main()
