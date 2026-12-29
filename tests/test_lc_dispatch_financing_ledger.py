"""#728 synthetic financial household accounting and aggregation."""
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import dispatch_financing_ledger as src


def case(caps=(.3, .3, .3), quote=1.9, slope=.2):
    p = SimpleNamespace(beta=.9, gamma=(1.,)*4, debt_floors=(-10., -10., -1.),
                        shock_scales=(.1,)*4)
    m = SimpleNamespace(p=p, e=.25, late=.25, pickup_r=.09375, flex_k=1., u=1.,
                        title_excluded=0., eps=src.rows.sequence.contingent.SIGNS.copy(),
                        prob=np.full(16, 1./16))
    n = 8
    x = [np.zeros((8**d, 27)) for d in range(5)]
    v = [np.zeros((8**d, 32)) for d in range(5)]
    x[1][:, 5] = .2
    h = np.tile([-caps[0], caps[1], caps[0]-caps[1]], (n, 1))
    v[1][:, 24:26] = h[:, :2]
    # Current harmonic means give all three owners E[M]=q=.9.
    c = np.tile([1., 1.5, 1.5, 2.-slope**2/2.], (n, 1))
    b = np.tile([-2., -4., 0., 6.], (n, 1))
    z = dict(spot=np.full(n, 2.), forward=np.full(n, quote), h=h, bond_price=np.full(n, .9),
             next_bonds=b, consumption=c, c=np.full(n, .2), due_next=np.full(n, .2),
             planned=np.full(n, .4), collateral=np.full(n, .1))
    y = np.repeat(x[1][:, None, :], 16, axis=1)
    y[:, :, 3] = .1*m.eps[:, 3]
    y[:, :, 11:14] = b[:, None, :3]
    y[:, :, 14:16] = h[:, None, :2]
    y[:, :, 16] = quote
    y[:, :, 17] = .4
    x[2] = y[:, 1::2].reshape(-1, 27).copy()
    sign = np.tile(m.eps[:, 0], n)
    price = 2.+sign
    later = np.column_stack([np.ones_like(sign), 2.+sign, 2.-sign, 2.+slope*sign])
    q1 = .8+.1*sign
    b2 = (6.+h[0, 2]*(price-quote)-later[:, 3])/q1
    f = dict(spot=price, consumption=later, bond_price=q1,
             next_bonds=np.column_stack([-b2, np.zeros((len(price), 2)), b2]))
    m.successors = lambda state, current: y
    def allocation(state, control):
        if len(state) == n:
            return z
        if len(state) == n*16:
            return f
        return {k: a[1::2] for k, a in f.items()}
    t = SimpleNamespace(m=m, prob=np.full(8, .125), allocation=allocation)
    return (t, x, v, 1, caps), z, f


class FinancingTests(unittest.TestCase):
    def test_zero_position_does_not_zero_the_premium(self):
        args, _, _ = case()
        r = src.extract(*args)
        self.assertEqual(tuple(r), src.FIELDS)
        self.assertTrue(all(a.shape == (8,) for a in r.values()))
        for key in ('ordered', 'I_short', 'D_long', 'F_interior', 'F_zero', 'eligible_breach'):
            assert_allclose(r[key], 1.)
        for key in ('premium', 'reinvestment'):
            assert_allclose(r[key], .05)
        for key in ('position', 'valuation', 'tied', 'credit_binding'):
            assert_allclose(r[key], 0., atol=1.e-14)
        assert_allclose(r['margin_I'], .2)
        assert_allclose(r['margin_D'], .3)
        assert_allclose(r['B'], .15)
        assert_allclose(r['exposure_excess'], .15)
        # Two-state example with G(low)=4.2, G(high)=3.8.
        assert_allclose(r['bond_price'], -.25*.1*(4.2/.7+3.8/.9)/2.)
        assert_allclose(r['bond_price']+r['bond_quantity'], .05)

    def test_opposite_positions_and_nonzero_valuation_at_financial_bound(self):
        for caps in ((.3, .1, .3), (.1, .3, .3), (.3, .1, .2)):
            bound = caps[-1] == .2
            args, _, _ = case(caps, 1.85 if bound else 1.9)
            r = src.extract(*args)
            assert_allclose(r['position'], (caps[0]-caps[1])*.25)
            assert_allclose(r['valuation'], .025 if bound else 0., atol=1.e-14)
            assert_allclose(r['reinvestment'], .05-r['position'], atol=1.e-14)
            assert_allclose(r['F_interior'], float(not bound))
            assert_allclose(r['eligible_breach'], float(caps[1] > .15))

    def test_flat_consumption_secant_and_binding_credit(self):
        args, z, _ = case((.3, .1, .3), 2., 0.)
        z['next_bonds'][:, 2] = -1.
        z['next_bonds'][:, 0] += 1.
        z['consumption'][:, 2] *= .8
        args[1][2][:, 11:14] = np.repeat(z['next_bonds'][:, :3], 8, axis=0)
        args[0].m.successors(None, None)[:, :, 11:14] = z['next_bonds'][:, None, :3]
        r = src.extract(*args)
        assert_allclose(r['credit_binding'], 1.)
        assert_allclose(r['credit_multiplier'], .18)
        assert_allclose(r['position'], .05)
        assert_allclose(r['reinvestment'], -.05)
        assert_allclose(r['premium'], 0.)

    def test_valuation_tie_is_not_strict_ordering(self):
        args, _, _ = case(quote=1.5, slope=1.)
        r = src.extract(*args)
        assert_allclose(r['ordered'], 0.)
        assert_allclose(r['tied'], 1.)

    def test_unequal_month_sizes_use_month_weights_only_for_means(self):
        a = src.extract(*case()[0])
        b = src.extract(*case((.3, .1, .3))[0])
        out = src.aggregate([a, {k: np.tile(v, 3) for k, v in b.items()}])
        self.assertEqual((out['months'], out['addresses']), (2, 32))
        self.assertEqual(out['counts']['F_zero'], 8)
        self.assertEqual(out['means']['F_zero'], .5)
        self.assertAlmostEqual(out['means']['position'], .025)
        self.assertAlmostEqual(out['maxima']['position'], .05)
        self.assertAlmostEqual(out['minima']['position'], 0.)
        with self.assertRaises(ValueError):
            src.aggregate([dict(a, premium=a['premium']+.01)])

    def test_reject_bad_cash_credit_position_and_signed_kernel(self):
        args, z, f = case()
        f['consumption'][:, 3] += .1
        with self.assertRaisesRegex(ValueError, 'E33'):
            src.extract(*args)
        args, z, _ = case()
        z['consumption'][:, 2] *= .8
        with self.assertRaisesRegex(ValueError, 'E35'):
            src.extract(*args)
        args, z, _ = case()
        with self.assertRaisesRegex(ValueError, 'KKT'):
            src.extract(*args[:-1], [.4, .3, .3])
        with self.assertRaises(ValueError):
            src.extract(*args[:-1], [.3, .3, 0.])
        args[0].m.prob[0] = .2
        with self.assertRaises(ValueError):
            src.extract(*args)
        args, z, _ = case((.3, .1, .3))
        z['collateral'][:] = 20.
        with self.assertRaisesRegex(ValueError, 'E21'):
            src.extract(*args)


if __name__ == '__main__':
    unittest.main()
