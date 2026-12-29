"""Synthetic #790 controls: original queue rows, pricing mass and convex bounds."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_commit_order as order


def direct_rows(z, f1, f2):
    """Independently substitute the uneliminated raw #605 equations."""
    late, a, r = z['late'], z['loss'], z['pickup_r']
    e = z['advance_share']
    A = 1.+a*r/late
    B = -r-(1.-late)*a*r/late

    def value(f, suffix):
        marginal = z['P'+suffix]+z['flex_k']*np.maximum(0., f-z['flex_star'])
        revenue = f*marginal/z['alpha_s']
        return z['alpha_c']*revenue/z['picked'+suffix]

    w = z['prob']*z['M_D']
    w1 = z['prob1']*z['M_D1']
    v, v1 = value(f1, '1'), value(f2, '2')
    rush = z['share']*(f1+z['q_point1'])-a*z['free_prev1']
    advance1 = z['point1']+z['storage_linear']-z['share']*z['u']*np.maximum(0., rush)
    q, q1 = z['queue_shadow'], z['queue_shadow1']
    e20 = q+e/a*z['advance']-w@(A*v-(1.-e)*z['point1'])
    e201 = q1+e/a*advance1-(w1*(A*v1-(1.-e)*z['point2'])).sum(axis=1)
    term = late*q1+z['adjustment_c']*(z['C1']-z['C'])+B*v-r*z['storage_linear']
    e05 = z['adjustment_c']*(z['C']-z['Cprev'])-(1.-late)*q-w@term
    return e05, e20, e201


def fixture():
    rng = np.random.default_rng(790)
    z = dict(loss=.99, late=.25, advance_share=.25, pickup_r=.09375, share=.6,
             u=1.7, flex_star=.6, flex_k=.8, alpha_c=.15, alpha_s=.25,
             C=5., Cprev=5., C1=rng.uniform(4.8, 5.2, 8),
             adjustment_c=.15, storage_linear=.03, advance=.67,
             q_point1=rng.uniform(.3, .8, 8), free_prev1=np.linspace(.1, 1.3, 8),
             spotref=.4, pref=.6, queue_shadow=.1, queue_shadow1=np.zeros(8))
    for s, size in [('1', (8,)), ('2', (8, 8))]:
        for key in ('P', 'point', 'picked', 'flex'):
            z[key+s] = rng.uniform(.3, 1., size)
        suffix = '' if s == '1' else '1'
        z['M_D'+suffix] = rng.uniform(.5, 1.3, size)
        z['prob'+suffix] = np.full(size, .125)
    # Solve the linear queue rows and then move the inherited order so
    # the raw residuals are small but nonzero and differ across branches.
    def rows():
        return direct_rows(z, z['flex1'], z['flex2'])

    _, e20, e201 = rows()
    z['queue_shadow'] += 2.e-9-e20
    z['queue_shadow1'] += np.linspace(-4.e-9, 2.e-9, 8)-e201
    z['Cprev'] += (rows()[0]+1.e-9)/z['adjustment_c']
    z['E05'], z['E20'], z['E201'] = rows()
    return z


class CommitOrderTests(unittest.TestCase):
    def test_raw_combination_and_mass(self):
        z = fixture()
        check = order.identity(z)
        self.assertEqual(set(check), {'xi', 'tol', 'error'})
        self.assertLess(check['error'], 1.e-14)
        self.assertNotEqual(check['xi'], 0.)
        mass = np.mean(z['M_D'])
        self.assertAlmostEqual(check['tol'], 4.e-9+(.75+.25*mass)*6.e-9, places=19)

    def test_uneliminated_order_at_changed_shipments(self):
        z = fixture()
        for f1, f2 in [(np.zeros(8), np.zeros((8, 8))),
                       (z['flex1'][::-1], z['flex2'].T),
                       (1.4*z['flex1'], .3*z['flex2'])]:
            raw, queue, next_queue = direct_rows(z, f1, f2)
            ref = raw+.75*queue+.25*((z['M_D']*z['prob'])@next_queue)
            self.assertAlmostEqual(order.eval_order(z, f1, f2), ref, places=14)

    def test_prepayment_discount_is_first_branch_only(self):
        z = fixture()
        f, g = z['flex1'], z['flex2']
        z['free_prev1'][:] = 0.
        actual = order.eval_order(z, f, g)
        z['u'] = 0.
        original = order.eval_order(z, f, g)
        expected = -.25*.25/.99*.6**2*1.7*np.mean(z['M_D']*(z['q_point1']+f))
        self.assertAlmostEqual(actual-original, expected, places=14)

    def test_separate_scaled_budgets_and_identity_mismatch(self):
        for key, val in [('E05', 4.1e-9), ('E20', 6.1e-9), ('E201', np.full(8, -6.1e-9))]:
            z = fixture()
            z[key] = val
            with self.assertRaisesRegex(ValueError, 'scaled'):
                order.identity(z)
        z = fixture()
        z['E05'] += 1.e-9
        with self.assertRaisesRegex(ValueError, 'identity'):
            order.identity(z)

    def test_full_hulls_and_kink_support(self):
        z, s = fixture(), 3
        z['flex1'][:3] = [0., .2, .6]
        f = np.r_[z['flex1'], z['flex2'][s]]
        upper = 1.7*f
        lines = order.envelopes(z, s, upper[:8], upper[8:])
        lo, intercept = lines['lo_slope'], lines['lo_constant']
        hi = lines['hi_slope']
        self.assertEqual(lo.shape, (16, 4))
        self.assertEqual(intercept.shape, lo.shape)
        self.assertEqual(hi.shape, (16,))
        np.testing.assert_array_equal(lines['hi_constant'], np.zeros(16))
        p = np.r_[z['P1'], z['P2'][s]]
        scale = .15/.25/np.r_[z['picked1'], z['picked2'][s]]

        def value(x):
            return scale*x*(p+.8*np.maximum(x-.6, 0.))

        for x in np.linspace(0., upper, 37):
            self.assertTrue(np.all(lo*x[:, None]+intercept <= value(x)[:, None]+1.e-14))
            self.assertTrue(np.all(hi*x >= value(x)-1.e-14))
        for x in (f, upper, np.minimum(.6, upper)):
            np.testing.assert_allclose((lo*x[:, None]+intercept).max(axis=1),
                                       value(x), atol=1.e-14, rtol=0.)
        np.testing.assert_allclose(hi*upper, value(upper), atol=1.e-14, rtol=0.)

    def test_no_negative_or_partial_shipments_and_no_short_box(self):
        z = fixture()
        for bad in (-z['flex1'], z['flex1'][:7]):
            with self.assertRaises(ValueError):
                order.eval_order(z, bad, z['flex2'])
        with self.assertRaises(ValueError):
            order.envelopes(z, 0, z['flex1'], z['flex2'][0]*.9)
        with self.assertRaises(ValueError):
            order.envelopes(z, 8, z['flex1'], z['flex2'][0])


if __name__ == '__main__':
    unittest.main()
