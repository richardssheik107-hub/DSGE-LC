"""Synthetic signed support, inventory and lock checks. No historical trees."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_arrival_audit as audit


class ArrivalAudit(unittest.TestCase):
    def setUp(self):
        p = SimpleNamespace(beta=.91, gamma=[1., 2., 3., 4.], shock_scales=[0., 0., 0., .1],
                            shock_persistence=[0., 0., 0., .7], inventory_survival=.99,
                            storage_linear=.02, storage_quadratic=.05)
        self.m = SimpleNamespace(p=p, kR=2.5, kB=1.3, ns=27, nu=26, e=.25, late=.25, tau=.5,
                                 pickup_r=.09375, title_excluded=0., loss=.99, u=1., flex_k=1.,
                                 storage=True, qref=1., pref=1., eps=audit.SIGNS.copy(),
                                 prob=np.full(16, 1./16))
        inner = SimpleNamespace(ns=27, nu=32, m=self.m, clock=self.m, ix=1, mode="near",
                                lam=1., closure="worker", extra=False, volume=1., unit=1.,
                                prob=np.full(8, 1./8))
        self.t = SimpleNamespace(m=self.m, inner=inner, level=1., start=np.ones((1, 27)))
        self.X = [np.ones((8**j, a)) for j, (a, _) in enumerate(audit.WIDTHS)]
        self.V = [np.ones((8**j, b)) for j, (_, b) in enumerate(audit.WIDTHS)]

    def ore_data(self):
        now, later = np.ones((2, 4)), np.ones((2, 16, 4))
        now[:, 1] = (1.1, .7)
        prices = np.repeat(np.linspace(.7, 1.9, 8), 2)
        later[:, :, 1] = prices
        M = self.m.p.beta*(now[:, 1, None]/prices)**2
        discount = np.zeros((2, 16, 3))
        discount[:, :, 0] = M/16
        rho = np.zeros((2, 16, 2))
        rho[:, :, 0] = [prices-1., .2-prices/4]
        rho[:, :, 1] = prices**2
        # Direct sums of utility-weighted prices. Producer pricing need not equal a bond price.
        expected = (M[:, :, None]*rho).sum(1)/16
        levels = 1.+(expected[:, 0]*16/M.sum(1))/self.m.kR
        end = np.array([[.21, -.17], [-.32, .44]])
        z = dict(consumption=now, posted_sc=levels.copy(), raw_rho=expected-self.m.kB*end,
                 raw_end=end, bond_price=np.array([.31, .6]))
        buy = np.ones_like(rho)
        buy[:, :, 0] = levels[:, None]
        return z, dict(consumption=later, raw_rho=rho, raw_buy=buy), discount, levels

    def test_full_discount_and_two_eulers(self):
        z, full, d, r = self.ore_data()
        ore, lock, errors = audit._ore(self.m, z, full, d, r)
        self.assertEqual(ore.shape, (2, 2))
        self.assertEqual(lock.shape, (2,))
        self.assertLess(max(errors.values()), 2.e-14)
        # An equal-probability unweighted average of shadow prices would give the wrong order.
        self.assertGreater(np.max(abs(self.m.kR*(r-1)-full["raw_rho"][:, :, 0].mean(1))), .1)
        z["raw_end"][0, 0] += 1.
        z["raw_rho"][1, 1] -= 2.
        ore, lock, errors = audit._ore(self.m, z, full, d, r)
        np.testing.assert_allclose(ore, [[1.3, 0.], [0., -2.]], atol=1e-14)
        self.assertAlmostEqual(errors["cross_raw"], 1.3)
        self.assertAlmostEqual(errors["ore_scaled"], 2./self.m.kR)
        self.assertAlmostEqual(errors["lock_raw"], 0.)

    def test_omitted_twin_or_wrong_kernel(self):
        z, full, d, r = self.ore_data()
        full["raw_rho"][0, 0, 0] += 1.
        full["raw_buy"][1, 14, 0] -= .5
        d[0, 0, 0] += 2.
        _, lock, errors = audit._ore(self.m, z, full, d, r)
        self.assertGreater(errors["arrival_twins"], .1)
        self.assertAlmostEqual(errors["arrival_kernel"], 2.)
        self.assertAlmostEqual(errors["arrival_link"], .5)
        self.assertAlmostEqual(lock[0], -self.m.p.beta*(1.1/.7)**2/16)
        self.assertAlmostEqual(errors["lock_scaled"], abs(lock[0])/self.m.kR)
        with self.assertRaises(ValueError):
            audit._ore(self.m, z, full, d[:, 1::2], r)

    def test_final_parent_keeps_both_eulers_without_order(self):
        z, full, d, _ = self.ore_data()
        del z["posted_sc"]
        z["raw_end"][1, 1] += .5
        ore, lock, checks = audit._ore(self.m, z, full, d, None)
        self.assertIsNone(lock)
        self.assertAlmostEqual(ore[1, 1], .65)
        self.assertNotIn("lock_raw", checks)
        self.assertAlmostEqual(checks["ore_raw"], .65)

    def test_same_order_for_siblings_only(self):
        with patch.object(audit.timed, "transition", return_value=np.zeros((2, 16, 27))):
            x, v = self.X[1][:2], self.V[1][:2]
            v[:, 32] = [.5, 1.25]
            y = audit._successors(self.t.inner, x, v, {}, self.X[2][:16])
            np.testing.assert_array_equal(y[:, :, 27], np.repeat(v[:, 32:33], 16, axis=1))
            with self.assertRaises(ValueError):
                audit._successors(self.t.inner, x, v, {}, self.X[2][:16, :27])
            tail = audit._successors(self.t.inner, x, v[:, :32], {}, self.X[2][:16, :27])
            self.assertEqual(tail.shape, (2, 16, 27))

    def test_layout_and_original_thresholds(self):
        audit._layout(self.t, self.X, self.V, dict(sign=3))
        self.t.level = .5
        with self.assertRaises(ValueError):
            audit._layout(self.t, self.X, self.V, dict(sign=3))
        self.t.level = 1.
        bad = list(self.V)
        bad[3] = self.V[2]
        with self.assertRaises(ValueError):
            audit._layout(self.t, self.X, bad, dict(sign=3))
        self.m.eps[0, -1] *= -1
        with self.assertRaises(ValueError):
            audit._layout(self.t, self.X, self.V, dict(sign=3))
        for field in audit.accounts.CHECKS:
            self.assertEqual(audit.ALIASES[field], "ledger")
        self.assertEqual(audit.ck.threshold(audit.ALIASES["arrival_link"]), 1e-11)

    def test_opening_restored_on_bad_replay(self):
        saved = self.t.start
        second = [layer.copy() for layer in self.X]
        for j, layer in enumerate(second):
            layer[:, 3] -= .2*.7**j

        def sign(t, x, v, key, k):
            np.testing.assert_array_equal(t.start, x[0])
            return dict(sign=k)

        def opening(t, key, k):
            return np.r_[(self.X if k == 3 else second)[0][0], 0.]

        with patch.object(audit.base, "_opening", side_effect=opening), \
                patch.object(audit, "_sign", side_effect=sign), \
                patch.object(audit, "_rebuild", side_effect=[self.X, second, self.X, second]):
            out = audit.verify(self.t, self.X, self.V, dict(sign=3))
            self.assertEqual(out, [dict(sign=3), dict(sign=2)])
            self.assertIs(self.t.start, saved)
            second[3][12, 27] += .1
            with self.assertRaises((ValueError, AssertionError)):
                audit.verify(self.t, self.X, self.V, dict(sign=3))
            self.assertIs(self.t.start, saved)


if __name__ == "__main__":
    unittest.main()
