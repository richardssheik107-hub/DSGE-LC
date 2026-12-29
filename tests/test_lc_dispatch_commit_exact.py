"""Nonlinear #790 checks on synthetic arrays. No private archives needed."""
import json
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_commit_exact as check


def fixture():
    """A constant interior carry path and an exactly balanced order row."""
    z = dict(loss=.99, share=.25, u=.4, flex=.5, q_point=.1, free_prev=.3, free=.3,
             pickup_r=.09375, late=.25, advance_share=.25, adjustment_c=.15,
             P=1., charge=.2, tau=.5, storage_linear=.01, storage_quadratic=.02,
             k_stock=.5, alpha_c=.2, alpha_s=.2, flex_star=.7, flex_k=.3,
             C=1., pref=.6, qref=.5, spotref=.8)
    for s, shape in (('1', (8,)), ('2', (8, 8))):
        for name, value in dict(P=1., charge=.2, q_point=.1, batch=.2, picked=1., C=1.,
                                Q=.703, flex=.5).items():
            z[name+s] = np.full(shape, value)
        for name, value in dict(prob=.125, M_I=1.016/.99, M_D=.95).items():
            z[name+('' if s == '1' else '1')] = np.full(shape, value)
    # Use the explicit current/next pickup tranches rather than two shadows.
    m, e, l, a, r = .95, .25, .25, .99, .09375
    now = (1.-l)*e*1.11/a
    first = (1.-l-r)*.5-(1.-l)*(1.-e)*1.1-l*e*1.11/a-r*.01
    second = (l+a*r)*.5-l*(1.-e)*1.1
    z['Cprev'] = 1.+(now-m*first-m*m*second)/.15
    return z


def evaluate(z, s=3, **edits):
    arg = dict(q1=z['Q1'], f1=z['flex1'], q2=z['Q2'][s], f2=z['flex2'][s])
    return check.exact(z, s, **dict(arg, **edits))


class CommitExact(unittest.TestCase):
    def test_native_units_and_propagated_two_row_error_budget(self):
        z = fixture()
        answer = evaluate(z)
        json.dumps(answer, allow_nan=False)
        self.assertTrue(answer['flow_ok'] and answer['owner_ok'] and answer['buyer_ok'])
        self.assertLess(answer['g_error'], 1.e-14)
        self.assertAlmostEqual(answer['xi'], 0.)
        self.assertAlmostEqual(answer['xi_tol']/check.TOL, .8+.6*(.75+.25*.95))
        z['Cprev'] += 1.01*answer['xi_tol']/.15
        self.assertFalse(evaluate(z)['buyer_ok'])

    def test_off_path_inventory_moves_all_eight_later_carry_values(self):
        z = fixture()
        q = z['Q1'].copy()
        q[7] += .1  # different first child from the selected one
        out = evaluate(z, q1=q)
        mu = 1.016/.99
        self.assertAlmostEqual(out['g_parent'], -.5*.1*mu/8.)
        self.assertAlmostEqual(out['g_first'][7], .1*(.02+.5+mu*.5*.01))
        np.testing.assert_allclose(out['g_first'][:7], 0., atol=1.e-14)
        self.assertTrue(out['buyer_ok'])
        self.assertFalse(out['owner_ok'])

    def test_nonselected_grandchildren_urgency_uses_new_free_stock(self):
        z = fixture()
        first = z['Q1'].copy()
        first[4] -= .2
        out = evaluate(z, q1=first)
        # All eight later U values rise, despite their unchanged actions.
        U2 = .4*(.25*(.5+.1)-.99*.1)
        expected = (.02+.5)*(-.2)-(1.016/.99)*(.99*.75*U2+.5*.002)
        self.assertAlmostEqual(out['g_first'][4], expected)
        self.assertAlmostEqual(out['xi'], 0.)

    def test_second_marginal_uses_same_child_and_nonuniform_discount(self):
        z = fixture()
        z['M_D1'][3, 6] = 1.35
        before = evaluate(z)
        q = z['Q2'][3].copy()
        f = z['flex2'][3].copy()
        q[6] += .4
        f[6] += .4
        after = evaluate(z, q2=q, f2=f)
        change = .9*(1.+.3*.2)-.5
        expected = -(.25+.99*.09375)*(.95/8.)*(1.35/8.)*change
        self.assertAlmostEqual(after['xi']-before['xi'], expected)
        self.assertTrue(after['owner_ok'])  # received from added Q, no urgency
        self.assertEqual(z['flex2'][3, 6], .5)
        self.assertEqual(z['Q2'][3, 6], .703)
        self.assertFalse(after['buyer_ok'])

    def test_advance_repricing_hinge_and_full_kernel_mass(self):
        z = fixture()
        q, f = z['Q1'].copy(), z['flex1'].copy()
        q[0] += .8
        f[0] += .8
        out = evaluate(z, q1=q, f1=f)
        U = .4*(.25*(1.3+.1)-.99*.3)
        dv = 1.3*(1.+.3*.6)-.5
        required = -.95/8.*((.75-.09375)*dv+.25*.25/.99*.25*U)
        self.assertAlmostEqual(out['xi'], required)
        self.assertAlmostEqual(out['g_first'][0], -.25*U)
        self.assertAlmostEqual(out['g_parent'], -(1.016/8.)*.75*U)

    def test_raw_product_scaled_minimum_and_one_sided_tolerances(self):
        z = fixture()
        for I, g, name in ((10., .2e-8, 'g_product'), (.1, .7e-8, 'g_scaled'),
                           (-.6e-8, 1., 'g_side')):
            verdict = check._seller(z, np.full(9, I), np.full(9, g))
            self.assertGreater(verdict[name], check.TOL)
            self.assertFalse(verdict['owner_ok'])

    def test_zero_boundary_and_no_silent_clipping(self):
        z = fixture()
        for amount in (0., -.5e-8, -1.1e-8):
            f = z['flex1'].copy()
            f[2] = amount
            row = evaluate(z, f1=f)
            self.assertEqual(row['min_flex'], amount)
            self.assertEqual(row['flow_ok'], amount >= -check.TOL)
            self.assertTrue(row['boundary'])
        for bad in (np.zeros((8, 1)), np.full(8, np.inf), np.zeros(8, dtype=complex)):
            with self.assertRaises(ValueError):
                evaluate(z, f1=bad)
        for bad in (-1, 8, True, 2.):
            with self.assertRaises(ValueError):
                check.exact(z, bad, z['Q1'], z['flex1'], z['Q2'][3], z['flex2'][3])
