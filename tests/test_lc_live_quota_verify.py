"""Synthetic checks of the finite-state position audit, without a model solve."""
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import live_buffer, live_quota as src, live_quota_verify as audit


def fixed_state(n):
    m = live_buffer.supply.Local(0).core
    x = np.tile(m.center, (n, 1))
    y = np.tile(m.positive_anchor, (n, 1))
    t = SimpleNamespace(m=m, extra=False, volume=.2)
    return t, x, y


class QuotaTests(unittest.TestCase):
    def test_normalized_prices_and_clearing(self):
        p = SimpleNamespace(beta=.98, gamma=[1., 2., 2., 1.])
        m = SimpleNamespace(p=p)
        spot = np.repeat([.8, 1.2], 8)
        consumption = np.ones((16, 4))
        consumption[:8, 1] = .5
        consumption[8:, 2] = .5
        z = dict(h=np.array([[-.2, .2, 0.]]), forward=np.ones(1),
                 consumption=np.array([[.1, 1., 2., 3.]]))
        f = dict(spot=spot, consumption=consumption)
        values, gap, w = audit.pricing(p, z, f)
        np.testing.assert_allclose(values, [[.88, 1.12, 1.]])
        np.testing.assert_allclose(values, src.values(m, z, f), atol=1.e-14, rtol=0.)
        np.testing.assert_allclose(gap/w.sum(1), [[-.12, .12, 0.]], atol=1.e-14, rtol=0.)
        for step in (.05, 1., 9.):
            eq, checks = audit.intervals(z['h'], values, z['forward'], .2, step)
            self.assertLess(max(checks.values()), 1.e-13)
            np.testing.assert_allclose(eq, src.projected(z['h'], z['forward'], values, .2, step),
                                       rtol=0., atol=1.e-13)
        _, reversed_sign = audit.intervals(-z['h'], values, z['forward'], .2, 1.)
        self.assertGreater(reversed_sign['regret'], .04)
        _, wrong_quote = audit.intervals(z['h'], values, z['forward']+.1, .2, 1.)
        self.assertGreater(wrong_quote['regret'], .01)

    def test_interior_and_owner_limits(self):
        h = np.array([[0., .1, -.1], [.1, -.2, .1], [.2, -.2, 0.]])
        q = np.array([[1., 1., 1.], [1., .8, 1.], [1.01, .99, 1.]])
        prices = np.ones(3)
        _, check = audit.intervals(h, q, prices, .2, .1)
        self.assertLess(max(check.values()), 1.e-13)
        q[0, 0] = 1.04
        _, bad = audit.intervals(h, q, prices, .2, .1)
        self.assertGreater(bad['interval'], .03)
        _, missed = audit.intervals(h, q, prices, .19, .1)
        self.assertGreater(missed['volume'], .009)

    def test_old_position_only_and_no_shadow_transfer(self):
        t, x, y = fixed_state(1)
        x[0, 14:16] = [-.04, .07]
        x[0, 16] -= .01
        now = np.array([[-.05, .1, -.05]])
        z = t.m.recover(x, y, now)
        balances, slack, wealth, settled = audit.cash(t, x, z)
        self.assertLess(max(balances.values()), 1.e-12)
        self.assertGreater(min(slack.min(), wealth.min()), 0.)
        np.testing.assert_allclose(settled, [[-.0004, .0007, -.0003]], rtol=0., atol=1.e-14)
        z['next_bonds'][0, 1] += .005
        z['next_bonds'][0, 2] -= .005
        altered, *_ = audit.cash(t, x, z)
        self.assertGreater(altered['budget'], .004)
        self.assertLess(altered['bond_clear'], 1.e-12)

    def test_constrained_stock_formula_keeps_payoff_term(self):
        t, x, y = fixed_state(1)
        z = t.m.recover(x, y, np.zeros((1, 3)))
        f = {k: np.repeat(a, 16, axis=0) for k, a in z.items()}
        # Deliberate off-equilibrium payoff shift. Goods controls are fixed.
        f['spot'] = f['spot']+.01
        support = np.repeat(x, 16, axis=0)
        _, wedge, sdf = audit.pricing(t.m.p, z, f)
        gap, _, check = audit.carry(t, x, z, support, f, wedge, sdf)
        self.assertAlmostEqual(gap[0], -.01*t.m.p.beta*t.m.p.inventory_survival)
        self.assertLess(check['e24_wedge'], 1.e-12)
        _, _, missing = audit.carry(t, x, z, support, f, wedge*0., sdf)
        self.assertGreater(missing['e24_wedge'], .009)
