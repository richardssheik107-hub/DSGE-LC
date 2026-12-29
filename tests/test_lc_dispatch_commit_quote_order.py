"""Synthetic #796 seller and buyer replays. No private input."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_commit_children as children
from scripts.lc_evidence import dispatch_commit_quote_order as order


def sample():
    rng = np.random.default_rng(796)
    z = dict(share=.6, u=1.1, loss=.99, advance_share=.25, late=.25, pickup_r=.09375,
             storage_linear=.02, storage_quadratic=.05, k_stock=.55,
             flex_k=1.1, flex_star=.3, alpha_c=.1, alpha_s=.15, pref=.57, spotref=.52,
             free_prev1=np.full(8, .27), E051=rng.uniform(-2.e-9, 2.e-9, 8),
             E201=rng.uniform(-2.e-9, 2.e-9, 8))
    for suffix, shape in [('1', (8,)), ('2', (8, 8))]:
        for name in ('P', 'flex', 'free', 'q_point', 'picked'):
            z[name+suffix] = rng.uniform(.05, .85, shape)
        entering = z['free_prev1'] if suffix == '1' else z['free1'][:, None]
        z['U'+suffix] = 1.1*np.maximum(.6*(z['q_point'+suffix]+z['flex'+suffix])-.99*entering, 0.)
    for name in ('prob1', 'M_I1', 'M_D1'):
        z[name] = rng.uniform(.35, 1.4, (8, 8))
    z['prob1'] /= z['prob1'].sum(1, keepdims=True)
    return z


def original(z, s):
    return dict(p1=z['P1'][s], p2=z['P2'][s], f1=z['flex1'][s], f2=z['flex2'][s],
                I=z['free1'][s], J=z['free2'][s])


class QuoteOrderTests(unittest.TestCase):
    def test_original_and_fixed_price_792(self):
        z = sample()
        f, g, I = z['flex1'][::-1], z['flex2'].T, .5*z['free1']
        expected = children.direct(z, f, g, I)
        for s in range(8):
            args = original(z, s)
            row = order.replay(z, s, **args)
            self.assertEqual(set(row), {'g', 'H', 'g_tol', 'H_tol', 'U1', 'U2', 'V2'})
            self.assertAlmostEqual(row['H'], z['E051'][s]+.75*z['E201'][s], places=14)
            self.assertAlmostEqual(row['g_tol'], 5.7e-9, places=19)
            w = z['prob1'][s]*z['M_D1'][s]
            self.assertAlmostEqual(row['H_tol'], 5.2e-9+(.75+.5*w.sum())*5.7e-9, places=19)
            args.update(f1=f[s], f2=g[s], I=I[s], J=z['free2'][s]*1.2)
            self.assertAlmostEqual(order.replay(z, s, **args)['H'], expected[s], places=13)

    def test_two_price_changes_multiply_new_receipts(self):
        z, s = sample(), 5
        args = original(z, s)
        args.update(f1=.24, f2=np.linspace(.03, .68, 8), I=.35)
        base = order.replay(z, s, **args)
        dp1, dp2 = .11, np.linspace(-.025, .17, 8)
        args.update(p1=args['p1']+dp1, p2=args['p2']+dp2)
        changed = order.replay(z, s, **args)
        w = z['prob1'][s]*z['M_D1'][s]
        v = z['prob1'][s]*z['M_I1'][s]
        dv = .1/.15*dp2*args['f2']/z['picked2'][s]
        dh = .75*.25/.99*dp1+w@((.75*.75+.25*.25/.99)*dp2-.65625*dv)
        self.assertAlmostEqual(changed['H']-base['H'], dh, places=13)
        self.assertAlmostEqual(changed['g']-base['g'], dp1-.99*(v@dp2), places=13)
        np.testing.assert_allclose(changed['V2']-base['V2'], dv, atol=1.e-14, rtol=0.)
        np.testing.assert_array_equal(changed['U2'], base['U2'])
        self.assertEqual(changed['U1'], base['U1'])

    def test_seller_expanded_gradient_and_stock_transmission(self):
        z, s = sample(), 3
        row = order.replay(z, s, .5, np.arange(1., 9.)/8., .15, np.full(8, .6),
                           .0, np.linspace(.1, .8, 8))
        w = z['M_I1'][s]*z['prob1'][s]
        u = 1.1*np.maximum(.6*(z['q_point2'][s]+.6), 0.)
        np.testing.assert_allclose(row['U2'], u)
        expected = .5+.02-.55*.27-.6*row['U1']
        expected -= w@(.99*(np.arange(1., 9.)/8.+.4*u)+.55*np.linspace(.1, .8, 8))
        self.assertAlmostEqual(row['g'], expected, places=13)
        args = original(z, s)
        old = order.replay(z, s, **args)
        args['J'] = args['J']+.1
        updated = order.replay(z, s, **args)
        self.assertEqual(old['H'], updated['H'])
        self.assertAlmostEqual(updated['g']-old['g'], -.055*w.sum(), places=13)

    def test_signed_outer_point_is_not_clipped(self):
        z, s = sample(), 2
        args = original(z, s)
        args['J'] = np.zeros(8)
        baseline = order.replay(z, s, **args)
        args['J'] -= 1.e-9
        shifted = order.replay(z, s, **args)
        self.assertGreater(shifted['g'], baseline['g'])

    def test_reject_invalid_branch_incomplete_and_nonfinite_rows(self):
        z = sample()
        for s in (True, -1, 8):
            with self.assertRaises(ValueError):
                order.replay(z, s, **original(z, 0))
        for key, value in [('I', [1.]), ('p2', np.full(8, np.nan)), ('f2', np.ones((8, 8)))]:
            with self.assertRaises(ValueError):
                order.replay(z, 0, **dict(original(z, 0), **{key: value}))


if __name__ == '__main__':
    unittest.main()
