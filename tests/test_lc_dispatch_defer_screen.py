"""Synthetic four-step conditional transitions, without tree solutions or files."""
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence.dispatch_defer_screen import screen


class Synthetic:
    def __init__(self):
        p = SimpleNamespace(inventory_survival=.8, alpha_s=.2, alpha_c=.3, beta=.9,
                            gamma=(1., 1., 2., 1.))
        self.prob = np.full(8, 1./8)
        self.m = SimpleNamespace(e=.25, late=.25, tau=.5, pickup_r=.09375, flex_k=1.,
                                 u=1., title_excluded=0., loss=.8, p=p, prob=np.full(16, 1./16),
                                 c0=SimpleNamespace(flexible=1.), successors=self.successors)
        self.corrupt = None
        x = np.zeros((1, 27))
        x[0, [3, 4, 5, 18, 19]] = [1., 10., 4., 1., 3.5]
        self.X = [x]
        self.V = []
        for i in range(5):
            v = np.zeros((8**i, 32))
            v[:, 0] = 1.+.5*i+np.arange(len(v))%8/8  # D consumption
            v[:, 1] = 1.+.1*i
            self.V.append(v)
            if i < 4:
                y = self.successors(x, self.allocation(x, v))[:, 1::2]
                x = y.reshape(-1, 27)
                self.X.append(x)

    def successors(self, x, z):
        y = np.zeros((len(x), 16, 27))
        y[:, :, 3] = np.tile([-1, 1], 8)
        for i, name in ((4, 'q'), (5, 'c'), (18, 'inv'), (19, 'due_next')):
            y[:, :, i] = z[name][:, None]
        return y

    def allocation(self, x, v):
        n = len(x)
        c, ds, inv = np.full(n, 4.), v[:, 1], np.ones(n)
        due, nxt = x[:, 19], .75*c+.25*x[:, 5]
        held, old = .09375*x[:, 5], .375*(due-.75*x[:, 5])
        picked, reserve = due-held+.8*old, nxt*.25/.8
        batch = .75*due+reserve
        free = inv-.8*x[:, 18]+ds
        q = batch+free
        consumption = np.ones((n, 4))
        consumption[:, 2] = v[:, 0]
        unit_spot = np.full(n, 2.)
        flex = unit_spot+np.maximum(ds-1., 0.)
        charge = v[:, 2]+.4
        z = dict(q=q, q_sc=q*.5, q_mica=q*.3, q_salt=q*.2, c=c, ds=ds, inv=inv,
                 plant_stock=inv+reserve+held, due=due, due_next=nxt, picked=picked,
                 held=held, held_old=old, gate_out=ds+picked, point_price=unit_spot+.5*charge,
                 spot=unit_spot, planned=q.copy(), batch_new=batch, unassigned=free,
                 client=reserve*.5, earmarked=reserve*.5, pb=np.ones(n), yb=flex*ds/.2,
                 charge=charge, flex_price=flex, consumption=consumption)
        if self.corrupt and (x[:, 3] < 0).any():
            z[self.corrupt][0] += .1
        return z

    def run(self, j):
        return screen(self, self.X, self.V, j)


class DeferScreen(unittest.TestCase):
    def test_discount_includes_consumption_and_immediate_reversal_only(self):
        t = Synthetic()
        row = t.run(0)
        now = .3*10./(3.5-.375+.8*.1875)-2.2
        later = .3*(2.1*1.1/.2)/(4.-.375+.8*.375)-2.2
        expected = .9*later*np.mean((1.5+np.arange(8)/8)**-2.)
        self.assertAlmostEqual(row['now'][0], now)
        self.assertAlmostEqual(row['discounted'][0], expected)
        self.assertAlmostEqual(row['g'][0], now-expected)
        self.assertLess(row['g'][0], 0.)
        self.assertEqual(row['upper'][0], 2.25)
        t.V[2][:, 2] += 100.
        np.testing.assert_array_equal(t.run(0)['g'], row['g'])
        t.V[1][:, 2] += 20.
        self.assertGreater(t.run(0)['g'][0], 0.)

    def test_node_order_and_level_conservation(self):
        t = Synthetic()
        for j in (0, 1, 2):
            row = t.run(j)
            self.assertTrue(all(v.shape == (8**j,) for v in row.values()))
            np.testing.assert_allclose(row['stock_change'], row['q']-row['gate_out']-row['loss'],
                                       rtol=0., atol=1.e-14)
            np.testing.assert_allclose(row['q'], row['q_mica']+row['q_sc']+row['q_salt'])
            np.testing.assert_allclose(row['upper'], .5625*t.X[j][:, 5])
            np.testing.assert_allclose(row['fresh'], .75*t.X[j][:, 19])
            np.testing.assert_allclose(row['g'], row['now']-row['discounted'])
            if j:
                self.assertGreater(np.ptp(row['discounted']), 0.)
        row['c_prev'][0] = 55.
        self.assertEqual(t.X[2][0, 5], 4.)

    def test_each_unstored_twin_and_stored_successor(self):
        t = Synthetic()
        for field in ('picked', 'q_sc', 'client', 'point_price', 'gate_out', 'plant_stock', 'planned'):
            t.corrupt = field
            with self.subTest(field=field), self.assertRaises(ValueError):
                t.run(2)
        t.corrupt = None
        t.X[3][-1, 19] += 1.e-4
        with self.assertRaises(ValueError):
            t.run(2)

    def test_wrong_arm_kernel_horizon_and_denominator(self):
        t = Synthetic()
        for j in (-1, 3, True):
            with self.assertRaises(ValueError):
                t.run(j)
        t.m.pickup_r = 0.
        with self.assertRaises(ValueError):
            t.run(1)
        t.m.pickup_r = .09375
        t.m.prob[0] += .01
        with self.assertRaises(ValueError):
            t.run(1)
        t.m.prob[:] = 1./16
        t.V[2][-1, 0] = 0.
        with self.assertRaises(ValueError):
            t.run(1)


if __name__ == '__main__':
    unittest.main()
