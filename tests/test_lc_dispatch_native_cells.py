"""Synthetic complete trees for the #707 native account reader."""

from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_native_cells as native


class Tree:
    prob = np.full(8, 1/8)

    def __init__(self):
        self.m = SimpleNamespace(
            e=.25, late=.25, tau=.5, loss=.99, share=.90, pickup_r=.09375,
            flex_k=.5, u=.5, title_excluded=0., usable=1., ded=.5,
            other=np.full(3, .5), mix=np.array([.5, .25, .25]),
            feed0=np.array([2., 1.]), prob=np.full(16, 1/16),
            p=SimpleNamespace(inventory_survival=.99))

    def allocation(self, x, v):
        m = self.m
        level, address = v[:, :2].T
        own = np.column_stack((3.+address, 2.+.5*address, 1.5+.1*level))
        open_ore, close_ore = x[:, 25:27], v[:, 2:4]/m.feed0-1.
        use = own[:, :2]/m.feed0
        buy = close_ore-open_ore+use
        reserve = m.e*4./m.loss
        batch = np.full(len(x), (1.-m.e)*4.+reserve)
        toll = m.tau*batch[:, None]*m.mix
        routes = own+toll
        q = routes.sum(axis=1)
        a = np.full_like(own, 20.)
        fields = {field+'_'+r: values[:, k]
                  for field, values in (('a', a), ('q', routes), ('toll', toll))
                  for k, r in enumerate(('sc', 'mica', 'salt'))}

        held = m.pickup_r*4.
        previous = x[:, 18]+reserve+held
        free = v[:, 4]
        stock = free+reserve+held
        gate = m.loss*previous+q-stock
        picked = np.full(len(x), 4.-held+m.loss*held)
        spot = np.exp(.03*level+.1*address)
        fields.update(q=q, toll=toll.sum(axis=1), own=own.sum(axis=1), inv=free,
                      c=np.full(len(x), 4.), due=x[:, 19], batch_new=batch,
                      unassigned=q-batch, space=np.column_stack((10.-own, 10.*m.mix-toll)),
                      raw_start=open_ore, raw_buy=buy, raw_use=use, raw_end=close_ore,
                      plant_stock=stock, gate_out=gate, picked=picked, ds=gate-picked,
                      spot=spot, forward=spot*np.exp(.02))
        return fields


def fixture():
    t = Tree()
    x, v = [np.zeros((1, 27))], []
    x[0][0, [5, 18, 19]] = [4., 2., 4.]
    for level in range(5):
        n = 8**level
        u = np.zeros((n, 32))
        u[:, 0], u[:, 1] = level, np.arange(n)/n
        u[:, 2] = (.6 if level == 4 else 1.+.05*level) + .1*u[:, 1]
        u[:, 3] = (.4 if level == 3 else .6+.03*level) + .1*u[:, 1]
        u[:, 4] = (.8 if level == 4 else 2.+.1*level) + .2*u[:, 1]
        v.append(u)
        if level < 4:
            z = t.allocation(x[level], u)
            state = np.zeros((n*8, 27))
            state[:, 5] = state[:, 19] = 4.
            state[:, 4] = np.repeat(z['q'], 8)
            state[:, 18] = np.repeat(z['inv'], 8)
            state[:, 25:27] = np.repeat(z['raw_end'], 8, axis=0)
            x.append(state)
    return t, x, v


class NativeCellsTests(unittest.TestCase):
    def test_targets_carry_levels_and_all_descendant_floors(self):
        t, x, v = fixture()
        for j in (1, 2):
            with self.subTest(j=j):
                n = 8**j
                out = native.extract(t, x, v, j)
                here = np.arange(n)/n
                parent = np.repeat(np.arange(n//8)/(n//8), 8)
                expected_floor = np.column_stack((.6+.1*here, .4+.1*here))
                np.testing.assert_allclose(out['floor'], expected_floor, rtol=0., atol=1.e-12)
                np.testing.assert_allclose(out['free'], 2.+.1*j+.2*here)
                np.testing.assert_allclose(out['free_floor'], (.8+.2*here)/.99**(4-j))
                self.assertEqual(out['prev'].shape, (n, 3))
                np.testing.assert_allclose(out['prev'].sum(axis=1), x[j][:, 4])
                np.testing.assert_allclose(out['q'][:, 0]-out['prev'][:, 0], here-parent)
                np.testing.assert_allclose(out['spot'], .03+.1*(here-parent))
                np.testing.assert_allclose(out['basis'], .02, atol=1.e-12)
                np.testing.assert_allclose(out['gate'], out['picked']+out['flex'])
                np.testing.assert_allclose(out['stock'],
                                           .99*out['prev_stock']+out['q'].sum(axis=1)-out['gate'])
                np.testing.assert_allclose(out['fresh_limit'], .1*(out['flex']+3.)-1.5)
                self.assertTrue((out['fresh_limit'] < 0.).all())
                np.testing.assert_allclose(out['ore'], v[j][:, 2:4])

    def test_mismatched_terminal_ore_rejected(self):
        t, x, v = fixture()
        x[4][3, 25] += .02
        with self.assertRaisesRegex(ValueError, 'Ore closure must be inherited'):
            native.extract(t, x, v, 1)

    def test_mismatched_future_free_carry_rejected(self):
        t, x, v = fixture()
        x[3][7, 18] += .02
        with self.assertRaisesRegex(ValueError, 'Free inventory must be inherited'):
            native.extract(t, x, v, 2)


if __name__ == '__main__':
    unittest.main()
