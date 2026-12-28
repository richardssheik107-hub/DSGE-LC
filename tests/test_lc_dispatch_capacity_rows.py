"""#662 synthetic lane order, ore conversion and deferral-forest tests."""
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_capacity_rows as rows


class Sample:
    def __init__(self, j):
        self.prob = np.full(8, 1./8)
        self.m = SimpleNamespace(
            prob=np.full(16, 1./16), e=.25, late=.25, tau=.5, pickup_r=.09375,
            title_excluded=0., u=1., flex_k=1., p=SimpleNamespace(inventory_survival=.8),
            other=np.full(3, .5), mix=np.array([.5, .25, .25]), ded=.8, usable=1.,
            feed0=np.array([2., 1.]), qref=2., successors=self.successors)
        self.j, self.corrupt, self.slack = j, False, 0.
        initial = np.zeros((1, 27))
        initial[0, [3, 4, 5, 18, 19]] = [1., 7., 4., 2., 4.]
        self.x, self.v = [initial], []
        for i in range(5):
            v = np.zeros((8**i, 32))
            v[:, 0] = 2.-.1*i
            v[:, 1] = (np.arange(len(v))%8-4)*.03
            self.v.append(v)
            if i < 4:
                self.x.append(self.next(self.x[-1], v))
        self.problem = SimpleNamespace(inner=self, m=self.m, start=self.x[j].copy(),
                                       allocation=self.allocation)
        self.X = [self.x[j].copy()]
        self.V = [v.copy() for v in self.v[j:]]
        self.V[0] = np.column_stack((self.V[0], np.full(8**j, .25)))
        self.V[0][:, 0] += .3
        self.V[0][:, 1] += .2
        self.V[1][:, 1] += .05
        for v in self.V[:-1]:
            self.X.append(self.next(self.X[-1], v))

    def next(self, x, v):
        z = self.allocation(x, v)
        y = self.successors(x, z)[:, 1::2].reshape(-1, 27)
        if v.shape[1] == 33:
            y = np.column_stack((y, np.repeat(z['defer'], 8)))
        return y

    @staticmethod
    def successors(x, z):
        y = np.zeros((len(x), 16, 27))
        y[:, :, 0] = np.repeat(np.arange(8), 2)
        y[:, :, 3] = np.tile([-1., 1.], 8)
        for i, k in ((4, 'q'), (5, 'c'), (18, 'inv'), (19, 'due_next')):
            y[:, :, i] = z[k][:, None]
        y[:, :, 25:27] = z['raw_end'][:, None, :]
        return y

    def allocation(self, x, v):
        n = len(x)
        d = v[:, 32]*2. if v.shape[1] == 33 else np.zeros(n)
        b = x[:, 27] if x.shape[1] == 28 else np.zeros(n)
        inv = v[:, 0]
        batch = 4.25+b-d
        toll = .5*batch[:, None]*self.m.mix
        own = np.tile([2., 1., 2.], (n, 1))
        hours = np.tile([4.+2.*self.slack, 6., 8.], (n, 1))
        use = own[:, :2]/self.m.feed0
        buy = np.column_stack((1.+v[:, 1], 1.-v[:, 1]))
        if self.corrupt:
            buy[x[:, 3] < 0., 0] += .01  # valid alone, but differs from the retained twin
        stock = inv+1.25+.375
        picked = 3.925+b-d
        q = (toll+own).sum(1)
        ds = q-batch+.8*x[:, 18]-inv
        z = dict(q=q, own=own.sum(1), toll=toll.sum(1), batch_new=batch, unassigned=q-batch,
                 inv=inv, c=np.full(n, 4.), plant_stock=stock, gate_out=ds+picked, ds=ds,
                 due=x[:, 19], due_next=np.full(n, 4.), picked=picked, held=np.full(n, .375),
                 held_old=np.full(n, .375), raw_start=x[:, 25:27], raw_buy=buy, raw_use=use,
                 raw_end=x[:, 25:27]+buy-use,
                 space=np.column_stack((hours*.5-own, hours*.8*self.m.mix-toll)))
        if v.shape[1] == 33 or x.shape[1] == 28:
            z.update(defer=d, backlog=b)
        for i, route in enumerate(rows.supply.ROUTES):
            z['q_'+route] = own[:, i]+toll[:, i]
            z['toll_'+route] = toll[:, i]
            z['a_'+route] = hours[:, i]
        return z

    def run(self, surprise=False):
        args = (self.problem, self.X, self.V) if surprise else ()
        return rows.row(self, self.x, self.v, self.j, *args)


class Rows(unittest.TestCase):
    def test_signed_levels_and_complete_successor_order(self):
        for j in (1, 2):
            t = Sample(j)
            t.slack = -1.e-12
            r = t.run()
            n = 8**j
            self.assertEqual(r['future'].shape, (n, 16, 2))
            self.assertTrue((r['room'][:, 0] < 0.).all())
            self.assertTrue((r['toll_room'][:, 0] > 0.).all())
            np.testing.assert_allclose(r['own'], np.tile([2., 1., 2.], (n, 1)))
            np.testing.assert_allclose(r['scale'], 7.125)
            np.testing.assert_allclose(r['free_gap'], .1)
            np.testing.assert_allclose(r['old']-r['stock'], .1)
            np.testing.assert_allclose(r['gate'], r['q']+.8*r['old']-r['stock'])
            expected = (1.+t.x[j+1][:, 25:27])*t.m.feed0
            np.testing.assert_allclose(r['ore'], expected[::8])
            delta = np.repeat((np.arange(8)-4)*.03, 2)
            future = r['ore'][:, None, :]+np.column_stack((2.*delta, -delta))
            np.testing.assert_allclose(r['future'], future)
            self.assertTrue((r['future'].min(axis=1) < r['ore']).all())

    def test_surprise_uses_new_receipts_and_same_preceding_stock(self):
        t = Sample(2)
        a, b = t.run(), t.run(True)
        for k in ('old', 'scale'):
            np.testing.assert_array_equal(a[k], b[k])
        np.testing.assert_allclose(b['free_gap'], -.2)
        np.testing.assert_allclose(b['q']-a['q'], -.25)
        np.testing.assert_allclose(b['gate']-a['gate'], -.55)
        np.testing.assert_allclose(b['ore']-a['ore'], np.tile([.4, -.2], (64, 1)))
        np.testing.assert_allclose(b['future']-a['future'], np.tile([.5, -.25], (64, 16, 1)))

    def test_detects_different_ore_in_an_unstored_twin(self):
        t = Sample(1)
        t.corrupt = True
        for surprise in (False, True):
            with self.assertRaises(ValueError):
                t.run(surprise)

    def test_rejects_spliced_opening_backlog_and_child_order(self):
        for i, col in ((0, 5), (1, 27), (1, 25)):
            t = Sample(1)
            t.X[i][-1, col] += .1
            with self.subTest(layer=i, column=col), self.assertRaises(ValueError):
                t.run(True)
        t = Sample(1)
        t.x[2][[0, 1]] = t.x[2][[1, 0]]
        with self.assertRaises(ValueError):
            t.run()


if __name__ == '__main__':
    unittest.main()
