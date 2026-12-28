"""Synthetic budget and Euler checks for the #699 dated adjustment bill."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_dated_cost as dated, dispatch_model
from tests.test_lc_dispatch_defer_problem import factory


def fixtures(t):
    x = np.repeat(t.s[None], 2, axis=0)
    x[:, 4] *= [.96, 1.07]
    v = t.start(x)
    v[:, 0] += [.017, -.02]
    v[:, 26] += [.003, .004]
    z = t.allocation(x, v)
    y = t.move(x, z).reshape(-1, 27)
    w = t.start(y)
    w[:, 0] += np.linspace(-.02, .03, len(y))
    w[:, 8] += np.linspace(.05, -.04, len(y))
    return x, v, z, y, w


def literal(aq, ratio, old, current):
    return .5*aq*((current-ratio*old)**2-(current-old)**2)


class DatedCostTests(unittest.TestCase):
    def test_target_budget_after_cell_dispatch(self):
        t = factory()
        with dispatch_model.installed(t, 'both'):
            x, v, before, _, _ = fixtures(t)
            aq, ratio = t.m.p.adjustment_q, 1.07
            increment = literal(aq, ratio, x[:, 4], before['q'])
            found = dated.bill(t, x, before, ratio)
            np.testing.assert_allclose(found, increment, rtol=0., atol=1.e-15)
            with dated.schedule(ratio)(t, 2, 2):
                after = t.allocation(x, v)
                b = increment/before['bond_price']
                np.testing.assert_allclose(after['cq']-before['cq'], increment, rtol=0., atol=1.e-14)
                np.testing.assert_allclose(after['raw_bond_sum']-before['raw_bond_sum'],
                                           -b, rtol=0., atol=1.e-14)
                moves = np.column_stack((0.*b, -b, 0.*b, b))
                np.testing.assert_allclose(after['next_bonds']-before['next_bonds'], moves,
                                           rtol=0., atol=1.e-14)
                for key in set(before)-{'cq', 'raw_bond_sum', 'next_bonds'}:
                    np.testing.assert_array_equal(after[key], before[key])

    def test_current_and_earlier_production_rows_against_bill_derivatives(self):
        t = factory()
        with dispatch_model.installed(t, 'both'):
            x, v, z, y, w = fixtures(t)
            aq, ratio, step = t.m.p.adjustment_q, .935, 1.e-5
            future = t.allocation(y, w)
            here = -((literal(aq, ratio, x[:, 4], z['q']+step)
                     - literal(aq, ratio, x[:, 4], z['q']-step))/(2.*step))
            q0 = np.repeat(z['q'], 8)
            discount = t.m.p.beta*(np.repeat(z['consumption'][:, 1], 8)
                                    /future['consumption'][:, 1])**t.m.p.gamma[1]
            derivative = (literal(aq, ratio, q0+step, future['q'])
                          - literal(aq, ratio, q0-step, future['q']))/(2.*step)
            earlier = -(discount*derivative).reshape(-1, 8).mean(1)
            install = dated.schedule(ratio)
            with install(t, 2, 2):
                affected = t.allocation(x, v)
                affected_successors = t.allocation(y, w)
            for layer, current, children, want in (
                (2, affected, future, here),
                (1, z, affected_successors, earlier),
                (0, z, future, np.zeros(2)),
                (3, z, future, np.zeros(2)),
            ):
                for scaled in (False, True):
                    base = t.equations(x, current, children, scaled)
                    with install(t, layer, 2):
                        found = t.equations(x, current, children, scaled)
                    delta = found-base
                    unit = t.m.c0.spot if scaled else 1.
                    np.testing.assert_allclose(delta[:, 3], want/unit, rtol=0., atol=1.e-11)
                    np.testing.assert_array_equal(np.delete(delta, 3, axis=1), 0.)

    def test_complex_step_for_account_and_future_chain_rule(self):
        t = factory()
        with dispatch_model.installed(t, 'both'):
            x, v, z, y, w = fixtures(t)
            ratio, h = 1.04, 1.e-23
            a = t.m.p.adjustment_q
            vc = v.astype(complex)
            vc[:, 0] += 1j*h
            xx = x.astype(complex)
            before = t.allocation(xx, vc)
            with dated.schedule(ratio)(t, 2, 2):
                after = t.allocation(xx, vc)
            expected = -a*(ratio-1.)*x[:, 4]*z['q']
            np.testing.assert_allclose((after['cq']-before['cq']).imag/h, expected, atol=1.e-14)

            f = t.allocation(y, w)
            varied = dict(f, q=f['q'].astype(complex))
            varied['q'][::8] += 1j*h
            before = t.equations(x, z, varied, False)
            with dated.schedule(ratio)(t, 1, 2):
                after = t.equations(x, z, varied, False)
            m = t.m
            discount = m.p.beta*(z['consumption'][:, 1]/f['consumption'][::8, 1])**m.p.gamma[1]
            np.testing.assert_allclose((after-before)[:, 3].imag/h, a*(ratio-1.)*discount/8., atol=1.e-14)

    def test_exact_noop_and_context_restoration(self):
        t = factory()
        with dispatch_model.installed(t, 'both'):
            m = t.m
            x, v, z, y, w = fixtures(t)
            before, snapshot = (m.recover, m.conditions), dict(vars(m))
            for layer in range(4):
                with dated.schedule(1)(t, layer, 2):
                    self.assertEqual((m.recover, m.conditions), before)
                    expected = t.allocation(x, v)
                    for key, val in z.items():
                        np.testing.assert_array_equal(expected[key], val)
                    np.testing.assert_array_equal(dated.bill(t, x, z, 1), 0.)
            with self.assertRaisesRegex(RuntimeError, 'exit'):
                with dated.schedule(.99)(t, 2, 2):
                    with self.assertRaisesRegex(ValueError, 'cannot nest'):
                        with dated.schedule(1)(t, 1, 2):
                            self.fail('Nested installation')
                    raise RuntimeError('exit')
            self.assertEqual(set(vars(m)), set(snapshot))
            self.assertEqual((m.recover, m.conditions), before)

        for ratio in (0., -1., np.nan, np.inf, True, 1.+0.j):
            with self.subTest(ratio=ratio), self.assertRaises(ValueError):
                dated.schedule(ratio)


if __name__ == '__main__':
    unittest.main()
