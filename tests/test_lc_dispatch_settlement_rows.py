"""Synthetic #710 conditional prices, with physical and collateral branch checks."""
from itertools import product
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_settlement_rows as rows
from tests.test_lc_dispatch_sequence_rows import sample


def example(j, axis):
    t, X, V, _, problem = sample(j, axis)
    owner = t if problem is None else problem
    t.mode, t.ix, t.extra, t.volume, t.unit = 'near', 1, False, .2, .1
    m = t.m
    m.c0.spot, m.c0.q = 1., 2.
    m.flex_k = m.u = .3
    m.p.shock_scales = [.01, .02, .03, 1.]
    n = 8**j
    # Each parent has its own conditional mean and nonzero dispersion.
    a = np.arange(n)[:, None]
    prices = 1.25+.003*a+np.linspace(-.12, .12, 8)*(1.+.01*a)
    V[j+1][:, 3] = np.log(prices.ravel())
    V[j][:, 4] = np.log(prices.mean(axis=1))-V[j][:, 3]
    allocate = owner.allocation
    def values(x, v):
        z = allocate(x, v)
        # Make both signs use identical physical controls. Only collateral differs.
        for name, fraction in zip(rows.sequence.ROUTES, m.mix, strict=True):
            z['q_'+name] = fraction*z['q']
        z.update(consumption=np.ones((len(x), 4)), h=np.zeros((len(x), 3)),
                 collateral=np.exp(x[:, 3]))
        return z
    owner.allocation = values
    return (t, X, V, j, problem), prices


class SettlementRows(TestCase):
    def test_all_openings_use_only_the_eight_following_decisions(self):
        for j, axis in product((1, 2), (None, 0, 1)):
            args, prices = example(j, axis)
            t, X, V, _, problem = args
            owner = t if problem is None else problem
            with patch.object(rows.risk, 'risk', wraps=rows.risk.risk) as check:
                result = rows.extract(*args)
            self.assertEqual(tuple(result), rows.ALL)
            self.assertTrue(all(a.shape == (8**j,) for a in result.values()))
            check.assert_called_once()
            full = check.call_args.args[2]
            np.testing.assert_allclose(full['spot'], np.repeat(prices.ravel(), 2))
            self.assertTrue((full['collateral'][::2] < full['collateral'][1::2]).all())
            z = owner.allocation(X[j], V[j])
            p = owner.allocation(X[j-1], V[j-1])
            prior_q = np.repeat(p['q'], 8)
            P, F = z['spot'], z['forward']
            expected = prices.mean(axis=1)
            levels = (P, F, expected, prices.var(axis=1), expected-F, expected-P, F-P,
                      np.log(F/P), np.log(expected/P), np.log(expected/F),
                      np.log(z['plant_stock']/np.repeat(p['plant_stock'], 8)),
                      (z['inv']-np.repeat(p['inv'], 8))/prior_q, z['gate_out']/prior_q, z['c']/prior_q)
            for k, a in zip(rows.FIELDS, levels, strict=True):
                np.testing.assert_allclose(result[k], a, atol=1.e-13, rtol=0.)
            self.assertGreater(np.min(result['outlook']-np.log(prices/P[:, None]).mean(1)), 0.)
            np.testing.assert_allclose(result['gap'], 0., atol=1.e-13)

    def test_restarted_states_and_second_menu_rejected(self):
        for i, col in ((2, 17), (3, 12), (3, 17), (3, 18), (4, 5)):
            args, _ = example(2, 1)
            args[1][i][0, col] += .02
            with self.subTest(i=i, col=col), self.assertRaises(ValueError):
                rows.extract(*args)
        args, _ = example(1, 0)
        args[2][1] = np.column_stack((args[2][1], np.zeros(8)))
        with self.assertRaises(ValueError):
            rows.extract(*args)

    def test_same_mean_and_same_variance_do_not_excuse_a_swapped_low_twin(self):
        args, _ = example(1, None)
        t = args[0]
        original = t.allocation
        def corrupt(x, v):
            z = original(x, v)
            if len(x) == 128:
                z['spot'][[0, 2]] = z['spot'][[2, 0]]
            return z
        t.allocation = corrupt
        with self.assertRaises(ValueError):
            rows.extract(*args)
