"""Portable conditional accounting on a synthetic three-opening tree."""
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import dispatch_v2_book_rows as src


class Toy:
    """Use fixed positions and constant financial consumption. No private files."""
    ix, mode, closure, extra, lam = 1, 'near', 'worker', False, 1.
    volume, unit = .3, .4
    prob = np.full(8, .125)

    def __init__(self, side=1, slope=.5):
        p = SimpleNamespace(beta=1., gamma=(1.,)*4, debt_floors=(-100.,)*3,
                            collateral_bar=.1, al=1., storage_linear=0.,
                            shock_scales=(.1,)*4, shock_persistence=(0., 0., 0., .5))
        c0 = SimpleNamespace(q=self.volume/src.strip.live_interest.prior()['near']['median'], spot=2.)
        self.m = SimpleNamespace(p=p, c0=c0, eps=src.rows.sequence.contingent.SIGNS.copy(),
                                 e=.25, late=.25, loss=.99, flex_k=1., u=1.,
                                 title_excluded=0., pickup_r=.09375, positive_anchor=np.ones(24),
                                 prob=np.full(16, 1./16), successors=self.successors)
        self.s = np.zeros(27)
        self.s[3] = side*.1
        self.s[11:14] = [0., -6., -6.]
        self.s[16] = 2.
        X, V = [self.s[None].copy()], []
        for d in range(5):
            x = X[-1]
            v = np.zeros((8**d, 32))
            sign = x[:, 0]
            v[:, 4] = np.log(x[:, 16]+.2*sign)
            v[:, 5] = np.log(2.+.1*d+.2*sign*(slope if d == 3 else .5))
            if d:
                v[:, 8:10] = np.repeat(V[-1][:, 8:10], 8, axis=0)-np.log(
                    1.+.2*sign[:, None]*np.array([-1., 1.]))
            v[:, 24:26] = [-self.volume, self.volume]
            V.append(v)
            if d < 4:
                X.append(self.successors(x, self.allocation(x, v))[:, 1::2].reshape(-1, 27))
        self.X, self.V = X, V

    def successors(self, x, z):
        y = np.repeat(x[:, None, :], 16, axis=1)
        y[:, :, 0] = self.m.eps[:, 0]
        y[:, :, 3] = .5*x[:, None, 3]+.1*self.m.eps[:, 3]
        y[:, :, 11:14] = z['next_bonds'][:, None, :3]
        y[:, :, 14:16] = z['h'][:, None, :2]
        y[:, :, 16] = z['forward'][:, None]
        y[:, :, 17] = z['planned'][:, None]
        return y

    def allocation(self, x, v):
        one, zero = np.ones(len(x)), np.zeros(len(x))
        y = np.exp(v[:, :24])
        P, F, q = y[:, 4:7].T
        cons = y[:, 7:11]
        payment = x[:, 14:16]*(P-x[:, 16])[:, None]
        yb = cons.sum(1)-.4
        invoice = .2*P
        income = np.column_stack((one, invoice-.1, yb-.5-invoice))
        income[:, 1:] += payment
        new = (x[:, 11:14]+income-cons[:, :3])/q[:, None]
        return dict(spot=P, forward=F, bond_price=q, h=src._positions(v[:, 24:26]),
                    collateral=.1*np.exp(x[:, 3]), consumption=cons, next_bonds=src._positions(new),
                    planned=one, q=.1*one, c=zero, ds=.2*one, point_price=P, advance_price=P,
                    w=one, nw=one, nd=.5*one, pb=one, yb=yb, dispatch_bill=zero,
                    cq=zero, cj=zero, extra=zero, adjustment=zero, ac=zero, storage=zero)


class CalendarBookTests(unittest.TestCase):
    def test_full_book_both_signs_and_targets(self):
        for sign in (1, -1):
            t = Toy(sign)
            for j in (1, 2):
                b, y = src.extract(t, t.X, t.V, j)
                self.assertEqual(tuple(b), src.BOOK)
                self.assertEqual(tuple(y), src.TARGET)
                self.assertTrue(all(a.shape == (73,) for a in b.values()))
                self.assertTrue(all(a.shape == (8**j,) for a in y.values()))
                self.assertTrue(all(abs(b[k]).max() < 1.e-12 for k in src.ERRORS))
                assert_allclose(b['H'], 2.1+.1*b['layer'])
                assert_allclose(b['owner_out'], 0.)
                assert_allclose(b['eligible_F'], 1.)
                for k in src.OWNERS:
                    assert_allclose(b['h_far_'+k], 0.)
                    assert_allclose(b['vertex_'+k], 0., atol=1.e-13)
                assert_allclose(y['mean_P'], y['F'])
                assert_allclose(y['mean_F'], y['H'])
                assert_allclose(y['expectation'], y['log_strip'], atol=1.e-13)
                assert_allclose(y['near_risk']+y['far_risk'], 0., atol=1.e-13)
                self.assertTrue((b['child_slack'] > 0.).all())

    def test_last_opening_can_fail_outside_target_layer(self):
        t = Toy(-1, 2.)
        b, y = src.extract(t, t.X, t.V, 1)
        self.assertEqual(len(y['P']), 8)
        assert_allclose(b['owner_out'], b['layer'] == 2)
        assert_allclose(b['kkt_I'][-64:], .04)
        assert_allclose(b['kkt_D'][-64:], .04)
        assert_allclose(b['vertex_I'][-64:], .012)
        assert_allclose(b['support_out_F'], 0.)

    def test_support_at_interior_and_bound(self):
        h = np.array([[.1, -.1, 0.], [.3, 0., -.3]])
        a = np.array([[0., 0., 0.], [.05, 0., -.02]])
        b = np.array([[.1, .2, 0.], [-.03, 0., 0.]])
        kkt, vertex, err = src._support(a, b, h, .3)
        assert_allclose(kkt, [[.1, .2, 0.], [0., 0., 0.]], atol=1.e-13)
        assert_allclose(vertex, .3*kkt, atol=1.e-13)
        self.assertLess(err.max(), 1.e-13)

    def test_no_far_trade_into_terminal(self):
        t = Toy()
        before = src.extract(t, t.X, t.V, 2)
        t.V[4][:, 5] = 50.
        after = src.extract(t, t.X, t.V, 2)
        for a, b in zip(before, after):
            for k in a:
                assert_allclose(a[k], b[k], rtol=0., atol=0.)

    def test_bad_collateral_signature_or_payment(self):
        for key in ('collateral', 'dispatch_bill'):
            t = Toy()
            base = t.allocation
            def change(x, v):
                z = base(x, v)
                z[key] = z[key]+.01
                return z
            t.allocation = change
            with self.assertRaises(ValueError):
                src.extract(t, t.X, t.V, 2)

    def test_invalid_inheritance_and_root(self):
        for level, col in ((0,3), (3,16), (2,14), (1,11)):
            t = Toy()
            t.X[level][-1, col] += .1
            with self.assertRaises(ValueError):
                src.extract(t, t.X, t.V, 1)


if __name__ == '__main__':
    unittest.main()
