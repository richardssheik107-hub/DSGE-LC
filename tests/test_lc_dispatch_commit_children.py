"""Synthetic tests for the eight first-month purchase Euler changes."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_commit_children as child


def charges(z, f, g, I):
    def service(receipt, point, entering):
        need = z['share']*(point+receipt)-z['loss']*entering
        return z['u']*np.where(need > 0., need, 0.)

    price = z['P2']+z['flex_k']*np.maximum(g-z['flex_star'], 0.)
    return (service(f, z['q_point1'], z['free_prev1']),
            service(g, z['q_point2'], I[:, None]),
            z['alpha_c']/z['alpha_s']*price*g/z['picked2'])


def sample():
    rng = np.random.default_rng(792)
    z = dict(late=.25, pickup_r=.09375, loss=.99, advance_share=.25, share=.6,
             alpha_c=.15, alpha_s=.25, flex_star=.45, flex_k=.7, u=1.1,
             spotref=.5, pref=.75, E051=rng.uniform(-4.e-9, 4.e-9, 8),
             E201=rng.uniform(-6.e-9, 6.e-9, 8), free_prev1=np.full(8, .19))
    for k in ('P2', 'picked2', 'flex2', 'q_point2', 'M_D1', 'prob1'):
        z[k] = rng.uniform(.1, .9, (8, 8))
    z['prob1'] /= z['prob1'].sum(axis=1, keepdims=True)
    for k in ('q_point1', 'flex1', 'free1'):
        z[k] = rng.uniform(.1, .9, 8)
    z['U1'], z['U2'], _ = charges(z, z['flex1'], z['flex2'], z['free1'])
    return z


class ChildOrderTests(unittest.TestCase):
    def test_original_residuals_and_tolerance(self):
        z = sample()
        terms = child.changes(z)
        self.assertEqual(set(terms), {'U1', 'U2', 'V2', 'constant', 'tol'})
        for k, v in terms.items():
            self.assertEqual(v.shape, (8, 8) if k in ('U2', 'V2') else (8,))
        w = z['M_D1']*z['prob1']
        np.testing.assert_allclose(terms['tol'], 5.e-9+7.5e-9*(.75+.5*w.sum(axis=1)))
        np.testing.assert_allclose(terms['U1'], -.75*.25*.6/.99)
        np.testing.assert_allclose(terms['U2'], -.25*.25*.6/.99*w)
        np.testing.assert_allclose(terms['V2'], -.65625*w)
        h = child.direct(z, z['flex1'], z['flex2'], z['free1'])
        np.testing.assert_array_equal(h, z['E051']+.75*z['E201'])
        np.testing.assert_array_equal(h, terms['constant'])

    def test_nonlinear_changes_and_conditional_weights(self):
        z = sample()
        terms = child.changes(z)
        f, g, I = z['flex1'], z['flex2'], z['free1']
        _, _, v0 = charges(z, f, g, I)
        for x, y, stock in ((f[::-1], g.T, I[::-1]), (2*f, .2*g, I),
                            (f, g, I*0.), (0.*f, 0.*g, I)):
            u1, u2, v2 = charges(z, x, y, stock)
            h = terms['constant']+terms['U1']*(u1-z['U1'])
            h += (terms['U2']*(u2-z['U2'])+terms['V2']*(v2-v0)).sum(axis=1)
            np.testing.assert_allclose(child.direct(z, x, y, stock), h, rtol=0., atol=1.e-14)

    def test_isolated_first_inventory_reprices_only_its_own_second_advance(self):
        z = sample()
        f, g, I = z['flex1'], z['flex2'], z['free1']
        old = child.direct(z, f, g, I)
        for i in range(8):
            stock = I.copy()
            stock[i] = 0.
            delta = child.direct(z, f, g, stock)-old
            self.assertLess(delta[i], 0.)
            np.testing.assert_array_equal(np.delete(delta, i), np.zeros(7))

    def test_second_queue_residual_change_requires_both_tolerances(self):
        z = sample()
        h = child.direct(z, z['flex1'], z['flex2'], z['free1'])
        # A perturbation of the second queue shadow enters E05 with
        # negative late weight. The first shadow has an independent offset.
        w = z['prob1']*z['M_D1']
        shift2 = np.full((8, 8), 2.*7.5e-9)
        shift1 = 7.5e-9-z['E201']
        new05 = z['E051']-.75*shift1-.25*(w*shift2).sum(axis=1)
        new20 = z['E201']+shift1
        back = new05+.75*new20+.25*(w*shift2).sum(axis=1)
        np.testing.assert_allclose(back, h, atol=1.e-22, rtol=0.)
        cap = 5.e-9+.75*7.5e-9+.25*(w*shift2).sum(axis=1)
        np.testing.assert_allclose(child.changes(z)['tol'], cap, atol=1.e-22, rtol=0.)

    def test_bad_shapes_raw_scales_and_original_rows(self):
        z = sample()
        with self.assertRaises(ValueError):
            child.direct(z, z['flex1'], z['flex2'].ravel(), z['free1'])
        for key in ('pref', 'spotref'):
            with self.assertRaises(ValueError):
                child.changes(dict(z, **{key: 0.}))
        with self.assertRaises(ValueError):
            child.changes(dict(z, E051=np.full(8, 6.e-9)))
        with self.assertRaises(ValueError):
            child.changes(dict(z, E201=np.full(8, 8.e-9)))
        with self.assertRaises(ValueError):
            child.changes(dict(z, M_D1=np.zeros((8, 8))))


if __name__ == '__main__':
    unittest.main()
