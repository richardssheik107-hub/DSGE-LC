"""Local synthetic checks for the #803 original-layout pool wrapper."""
from types import MethodType
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import (dispatch_model as dispatch, dispatch_pool_model as source,
                                 live_credit, live_endogenous_leaf, live_quota)
from tests.test_lc_live_cap_book import anchor


def tree(n=1):
    original, x, _ = anchor(False, n)
    core = object.__new__(live_quota.Quota)
    core.m = core.clock = original.m
    core.ns, core.nu, core.n = 27, 32, 24
    core.ix, core.mode, core.closure, core.extra, core.lam = 1, 'near', 'worker', False, 1.
    core.fixed = np.delete(np.arange(26), [3, 4, 7])
    core.place = 3+list(core.fixed).index(17)
    core.consumption = 9
    core.s = x[0].copy()
    core.center = core.m.center.copy()
    core.h, core.policy = np.zeros(3), np.zeros((24, 27))
    core.volume, core.unit = .15, .1
    core.prob = np.full(8, 1./8.)
    core.unconstrained = core.equations
    core.original_residual = core.residual
    core.inner = MethodType(live_endogenous_leaf.conditional, core)
    core.equations = MethodType(live_credit.equations, core)
    core.residual = MethodType(live_credit.residual, core)
    return core, x, np.zeros((n, 32))


def successors(pool, x, z, v):
    branches = np.repeat(v, 8, axis=0)
    branches[:, 0] += np.tile(np.linspace(-.012, .018, 8), len(x))
    return branches, pool.allocation(pool.move(x, z).reshape(-1, 27), branches)


class PoolModelTests(unittest.TestCase):
    def test_zero_embedding_and_context_do_not_alter_original(self):
        core, x, v = tree(2)
        v[:, 0] = [-.012, .019]
        x[:, 5] *= [1.02, .95]
        with dispatch.installed(core, 'both'):
            old = core.allocation(x, v)
            original_recover, original_conditions = core.m.recover, core.m.conditions
            core_root = core.s.copy()
            with source.installed(core, 0.) as pool:
                revised = pool.allocation(x, v)
                self.assertIs(pool.core, core)
                self.assertEqual((pool.ns, pool.nu, pool.lam), (27, 32, 1.))
                self.assertEqual(set(revised)-set(old),
                                 {'pool_use', 'pool_marginal_f', 'pool_marginal_l'})
                for key in old:
                    np.testing.assert_array_equal(revised[key], old[key], err_msg=key)
                np.testing.assert_array_equal(pool.move(x, revised), core.move(x, old))
                branches, next_z = successors(pool, x, revised, v)
                for scaled in (False, True):
                    np.testing.assert_array_equal(pool.residual(x, v, scaled=scaled),
                                                  core.residual(x, v, scaled=scaled))
                    np.testing.assert_array_equal(pool.equations(x, revised, next_z, scaled),
                                                  core.equations(x, old, next_z, scaled))
                    np.testing.assert_array_equal(pool.residual(x, v, branches, scaled),
                                                  core.residual(x, v, branches, scaled))
                pool.s[1] += .01
            self.assertIs(core.m.recover, original_recover)
            self.assertIs(core.m.conditions, original_conditions)
            np.testing.assert_array_equal(core.s, core_root)
            self.assertEqual(core.lam, 1.)

    def test_interpolation_and_cash_differences(self):
        core, x, v = tree(2)
        v[:, 0] = [-.014, .023]
        x[:, 5] *= [.92, 1.07]
        p = core.m.p
        s, c = p.alpha_s, p.alpha_c
        a = s+c
        with dispatch.installed(core, 'both'):
            old = core.allocation(x, v)
            for alpha in (1.e-9, .4, 1.):
                with self.subTest(alpha=alpha), source.installed(core, alpha) as pool:
                    z = pool.allocation(x, v)
                    for key in ('q', 'ds', 'picked', 'held', 'gate_out', 'spot', 'dispatch_bill',
                                'flex_price', 'plant_stock', 'point_price', 'advance_price', 'cq'):
                        np.testing.assert_array_equal(z[key], old[key], err_msg=key)
                    f, L = z['ds'], z['picked']
                    original_recipe = f**s*L**c
                    common_recipe = (s/a)**s*(c/a)**c*(f+L)**a
                    tech = p.ab*p.fixed_factor**p.phi*z['nd']**p.labor_share
                    np.testing.assert_allclose(z['yb'], tech*original_recipe**(1.-alpha)*common_recipe**alpha,
                                               atol=1.e-13, rtol=0.)
                    sales, original_sales = z['pb']*z['yb'], old['pb']*old['yb']
                    value = sales*((1.-alpha)*c/L+alpha*a/(f+L))
                    np.testing.assert_allclose(z['pool_marginal_l'], value, atol=1.e-14, rtol=0.)
                    np.testing.assert_allclose(z['pool_marginal_f'], z['flex_price'], atol=1.e-14, rtol=0.)
                    np.testing.assert_allclose(z['w']*z['nd'], p.labor_share*sales, atol=1.e-14, rtol=0.)
                    np.testing.assert_allclose(
                        z['queue_shadow']-z['shadow_due'],
                        p.beta*core.m.loss*core.m.pickup_r/core.m.late*value, atol=1.e-14, rtol=0.)
                    dw = z['w']*(z['nw']-old['nw'])/z['bond_price']
                    dd = (sales-original_sales-z['w']*(z['nd']-old['nd']))/z['bond_price']
                    allocation = np.column_stack((dw, np.zeros(len(x)), dd, -dw-dd))
                    np.testing.assert_allclose(z['next_bonds']-old['next_bonds'], allocation,
                                               atol=1.e-13, rtol=0.)
                    np.testing.assert_allclose(z['raw_bond_sum']-old['raw_bond_sum'], dw+dd,
                                               atol=1.e-13, rtol=0.)
                    if alpha < 1.e-8:
                        np.testing.assert_allclose(z['output'], old['output'], atol=1.e-7, rtol=0.)
                    if alpha == 1.:
                        np.testing.assert_allclose(z['pool_marginal_l'], z['flex_price'], atol=1.e-14, rtol=0.)

    def test_two_order_rows_and_original_other_dynamic_rows(self):
        core, x, v = tree(2)
        with dispatch.installed(core, 'both'), source.installed(core, .65) as pool:
            z = pool.allocation(x, v)
            _, future = successors(pool, x, z, v)
            m, p = core.m, core.m.p
            def child(key):
                return future[key].reshape(len(x), 8)
            paid = child('pool_marginal_l')
            weights = p.beta*(z['consumption'][:, None, 2]/
                              future['consumption'][:, 2].reshape(len(x), 8))**p.gamma[2]/8.
            shifted = m.loss*m.pickup_r/m.late
            due_value = paid+shifted*paid-(1.-m.e)*child('point_price')
            saving = p.adjustment_c*(child('c')-z['c'][:, None])+m.late*child('queue_shadow')
            cost = (m.pickup_r+(1.-m.late)*shifted)*paid+m.pickup_r*p.storage_linear
            raw = np.column_stack((
                p.adjustment_c*(z['c']-x[:, 5])-(1.-m.late)*z['queue_shadow']
                +np.sum(weights*(cost-saving), axis=1),
                z['queue_shadow']+m.e*z['advance_price']/m.loss-np.sum(weights*due_value, axis=1),
            ))
            full = {key: np.repeat(value, 2, axis=0) for key, value in future.items()}
            np.testing.assert_allclose(np.column_stack(pool.order_rows(x, z, full, False)), raw,
                                       atol=1.e-13, rtol=0.)
            other = np.delete(np.arange(32), [5, 20])
            for scaled in (False, True):
                native = core.equations(x, z, future, scaled)
                revised = pool.equations(x, z, future, scaled)
                np.testing.assert_array_equal(revised[:, other], native[:, other])
                units = [m.c0.spot, m.pref] if scaled else [1., 1.]
                np.testing.assert_allclose(revised[:, [5, 20]], raw/units, atol=1.e-13, rtol=0.)
                self.assertGreater(np.max(abs(revised[:, 5]-native[:, 5])), 1.e-4)

    def test_leaf_reprojects_unprojected_target_with_new_cash(self):
        core, x, v = tree(2)
        v[:, 0] = [-.017, .023]
        v[:, 9] = -.15
        with dispatch.installed(core, 'both'), source.installed(core, .8) as pool:
            z = pool.allocation(x, v)
            p, m = core.m.p, core.m
            target_slack = np.array([0., .52*m.c0.output])
            x[:, 13] += z['bond_price']*(target_slack+p.debt_floors[2]-z['next_bonds'][:, 2])
            z = pool.allocation(x, v)
            slack = z['next_bonds'][:, 2]-p.debt_floors[2]
            np.testing.assert_allclose(slack, target_slack, atol=1.e-13, rtol=0.)
            keep = np.r_[3:9, 10:32]
            for scaled in (False, True):
                desired = core.inner(x, v, None, scaled)
                with patch.object(core, 'residual', side_effect=AssertionError('old projection reused')):
                    rows = pool.residual(x, v, scaled=scaled)
                np.testing.assert_array_equal(rows[:, keep], desired[:, keep])
                index = (1.-z['omega'])*z['p0']**(1.-p.epsilon)+z['omega']*z['pb']**(1.-p.epsilon)-1.
                labor = z['w']-p.labor_weight*z['nw']**p.labor_elasticity_power*z['consumption'][:, 0]**p.gamma[0]
                units = [1., m.c0.wage, m.c0.output] if scaled else [1., 1., 1.]
                np.testing.assert_allclose(rows[:, :3], np.c_[index, labor, z['raw_bond_sum']]/units,
                                           atol=1.e-14, rtol=0.)
                np.testing.assert_allclose(rows[:, 9], np.maximum(desired[:, 9], -slack/m.c0.output),
                                           atol=1.e-14, rtol=0.)
                self.assertAlmostEqual(rows[0, 9], 0.)
                self.assertAlmostEqual(rows[1, 9], -.15)

    def test_complex_direction_and_original_schur_shape(self):
        core, x, v = tree()
        v[:, 0] = .025
        with dispatch.installed(core, 'both'), source.installed(core, .6) as pool:
            direction = np.zeros_like(v)
            direction[:, [0, 3, 4]] = [.37, -.11, .16]
            real_step, complex_step = 1.e-5, 1.e-24
            def eval_at(step):
                current = v+step*direction
                z = pool.allocation(x, current)
                moved = pool.move(x, z)
                parts = (z['pool_marginal_l'], z['yb'], z['next_bonds'], moved, pool.residual(x, current))
                return np.concatenate([item.ravel() for item in parts])
            finite = (eval_at(real_step)-eval_at(-real_step))/(2.*real_step)
            complex_result = eval_at(1j*complex_step).imag/complex_step
            self.assertGreater(np.max(abs(complex_result)), 1.e-3)
            np.testing.assert_allclose(complex_result, finite, atol=3.e-7, rtol=2.e-7)
            update, sensitivity = pool.block(x, v, None)
            self.assertEqual((update.shape, sensitivity.shape), ((1, 32), (1, 32, 27)))
            self.assertTrue(np.isfinite(update).all() and np.isfinite(sensitivity).all())

    def test_installation_guards(self):
        core, _, _ = tree()
        with self.assertRaises(ValueError):
            with source.installed(core, .5):
                self.fail('Installed without the BOTH context')
        with dispatch.installed(core, 'both'):
            for alpha in (float('nan'), -1.e-8, 1.001, True, np.array([.3])):
                with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                    with source.installed(core, alpha):
                        self.fail('Invalid technology weight')


if __name__ == '__main__':
    unittest.main()
