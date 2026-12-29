"""Synthetic checks of the #868 two-leg analytic tangent."""
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence.dispatch_industry_curve_check import calc


def _quote(t, v, dv, j, name, step):
    """Independent level evaluation, including both collateral twins."""
    gamma = t.m.p.gamma[3]*np.exp(step if name == 'gamma_F' else 0.)
    layers = [v[i]+step*dv[i] for i in range(j+2)]
    c = [.37*np.exp(a[:, 10]) for a in layers]
    near = [.54*np.exp(a[:, 5]) for a in layers]

    def value(i, payoff):
        before = c[i-1][:, None]
        after = np.repeat(c[i].reshape(-1, 8), 2, axis=1)
        w = .99*(before/after)**gamma/16.
        y = np.repeat(payoff.reshape(-1, 8), 2, axis=1)
        return (w*y).sum(axis=1)/w.sum(axis=1)

    H = value(j, near[j])
    later = value(j+1, near[j+1])
    J = value(j, later)
    return np.column_stack((np.log(near[j]/np.repeat(H, 8)),
                            np.log(later/np.repeat(J, 8))))


class CurveCheckTests(unittest.TestCase):
    def setUp(self):
        p = SimpleNamespace(gamma=(1., 2., 1.7, 2.4))
        self.t = SimpleNamespace(m=SimpleNamespace(p=p), prob=np.full(8, .125))
        rng = np.random.default_rng(868)

        def tree(width):
            return [rng.normal(scale=.18, size=(8**i, width)) for i in range(5)]
        self.x, self.v, self.dx, self.dv = map(tree, (27, 32, 27, 32))

    def evaluate(self, j, name):
        return calc(self.t, self.x, self.v, j, self.dx, self.dv, name)

    def test_physical_order_and_both_conditionings(self):
        for j in (1, 2):
            for name in ('demand_sigma', 'pickup_r', 'gamma_F'):
                with self.subTest(j=j, name=name):
                    actual = self.evaluate(j, name)
                    cs = _quote(self.t, self.v, self.dv, j, name, 1.e-25j)
                    self.assertEqual(actual.shape, (8**j, 2))
                    assert_allclose(actual, cs.imag/1.e-25, rtol=0., atol=2.e-14)

    def test_gamma_direct_at_both_dates_and_no_state_payment(self):
        for a in self.dv:
            a.fill(0.)
        for j in (1, 2):
            assert_allclose(self.evaluate(j, 'ore_sigma'), 0., atol=0.)
            actual = self.evaluate(j, 'gamma_F')
            self.assertTrue((abs(actual).max(axis=0) > 1.e-4).all())
            h = 1.e-5
            up, down = (_quote(self.t, self.v, self.dv, j, 'gamma_F', s) for s in (h, -h))
            assert_allclose(actual, (up-down)/(2*h), rtol=0., atol=1.e-10)

    def test_local_child_changes_do_not_cross_parents_or_reach_leaf(self):
        for a in self.dv:
            a.fill(0.)
        self.dv[3][8*23+1, 5] = 1.
        self.dv[4][:, 5] = 1.e6
        result = self.evaluate(2, 'chi')
        assert_allclose(result[:, 0], 0., atol=0.)
        np.testing.assert_array_equal(np.flatnonzero(result[:, 1]), np.arange(16, 24))
        self.assertGreater(result[23, 1], 0.)
        self.assertTrue((result[16:23, 1] < 0.).all())
        assert_allclose(self.evaluate(1, 'chi'), 0., atol=0.)

    def test_common_shifts_cancel_and_bad_support_fails(self):
        for a in self.dv:
            a[:, 5] = .45
            a[:, 10] = -.27
        assert_allclose(self.evaluate(2, 'storage_linear'), 0., atol=2.e-15)
        with self.assertRaises(ValueError):
            self.evaluate(3, 'k')
        self.t.prob[0] += .01
        with self.assertRaises(ValueError):
            self.evaluate(1, 'k')


if __name__ == '__main__':
    unittest.main()
