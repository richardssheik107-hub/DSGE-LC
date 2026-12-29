"""Public synthetic checks for an independent two-month economic replay."""
import json
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_commit_check as audit, dispatch_commit_joint as mod


def example(I=.3):
    """Constant physical book. Construct producer and buyer conditions separately."""
    a, e, r, c, d, f = .99, .25, .09375, .2, .25, .5
    charge, tau, linear, quadratic = .2, .5, .01, .02
    point, reserve, held = (1.-e)*c, e*c/a, r*c
    q = point+reserve+f+(1.-a)*I
    U = .4*max(0., d*(point+f)-a*I)
    picked = c-(1.-a)*held
    p = 1.+tau*charge
    m = .95
    pay = p-d*U+linear
    cost = (.75+.25*m)*e*pay/a+(.75*m+.25*m*m)*(1.-e)*p+m*r*linear
    units = (.75-r)*m+(.25+a*r)*m*m
    ratio = cost*picked/(units*f)
    seller = (1.-d*U+linear+quadratic*I)/(a*(1.+(1.-d)*U))
    z = dict(loss=a, share=d, u=.4, pickup_r=r, late=.25, advance_share=e, adjustment_c=.15,
             tau=tau, storage_linear=linear, storage_quadratic=quadratic,
             k_stock=.5, alpha_c=.2*ratio, alpha_s=.2, flex_star=.7, flex_k=.3,
             pref=.6, qref=.5, spotref=.8, Cprev=c, free_prev=I)
    levels = dict(P=1., Q=q, stock=I+reserve+held, held=held, reserve=reserve, free=I, flex=f,
                  charge=charge, C=c, q_point=point, batch=point+reserve, picked=picked, U=U)
    z.update(levels)
    for suffix, shape in (('1', (8,)), ('2', (8, 8))):
        for key, val in levels.items():
            z[key+suffix] = np.full(shape, float(val))
        for key, val in dict(prob=.125, M_I=seller, M_D=m).items():
            z[key+('1' if suffix == '2' else '')] = np.full(shape, val)
    return z


def levels(z):
    return [z[k].copy() for k in ('Q1', 'flex1', 'Q2', 'flex2')]


class CommitCheck(unittest.TestCase):
    def test_original_and_small_changes_match_native_replay(self):
        z = example()
        plain = audit.direct(z, 1, *levels(z))
        json.dumps(plain, allow_nan=False)
        self.assertTrue(plain['local_ok'])
        self.assertLess(max(abs(plain['xi']), plain['g_error']), 1.e-14)
        rng = np.random.default_rng(792)
        for s in range(8):
            values = levels(z)
            for i, v in enumerate(values):
                delta = rng.normal(0., 1.e-4, size=v.shape)
                if i == 2:
                    delta[np.arange(8) != s] = 0.
                v += delta
            direct = audit.direct(z, s, *values)
            # The #791 evaluator decodes model units via a parent-Q affine map.
            # Supply the same arrays as the constant term of that map.
            b = {}
            for key, v in zip(('q1', 'f1', 'q2', 'f2'), values, strict=True):
                b[key] = np.zeros((*v.shape, mod.D))
                b[key][..., -1] = v/z['Q']
            replay = mod.nonlinear(z, b, np.zeros(mod.D-1))
            for key, value in replay.items():
                if isinstance(value, bool):
                    self.assertEqual(value, direct[key])
                else:
                    np.testing.assert_allclose(direct[key], value, atol=1.e-12, rtol=0.)

    def test_zero_inventory_complementarity_both_signs(self):
        z = example(0.)
        z['M_I'] *= .8
        z['M_I1'] *= .8
        row = audit.direct(z, 4, *levels(z))
        self.assertEqual(row['min_free'], 0.)
        self.assertGreater(min(row['g_parent'], *row['g_first']), .1)
        self.assertTrue(row['owner_ok'])
        self.assertTrue(row['local_ok'])
        z['M_I1'][7] *= 2.
        row = audit.direct(z, 4, *levels(z))
        self.assertFalse(row['owner_ok'])
        self.assertLess(row['g_first'][7], 0.)
        self.assertGreater(row['g_side'], .1)

    def test_urgency_exact_hinge_and_sided_prices(self):
        z = example(.25*(.15+.5)/.99)
        self.assertAlmostEqual(z['U'], 0.)
        ref = audit.direct(z, 2, *levels(z))
        self.assertTrue(ref['local_ok'])
        for change in (-.01, .01):
            q, f, y, h = levels(z)
            q[1] += change
            f[1] += change
            row = audit.direct(z, 2, q, f, y, h)
            service = z['u']*z['share']*max(change, 0.)
            self.assertAlmostEqual(row['g_first'][1], -z['share']*service)
            self.assertAlmostEqual(row['g_parent'], -z['loss']*(1.-z['share'])*service*z['M_I'][1]/8)
            ratio = z['alpha_c']/z['alpha_s']/z['picked1'][1]
            self.assertAlmostEqual(row['xi'], -.95/8*((.75-.09375)*ratio*change+
                                   .25*.25/.99*z['share']*service))

    def test_unselected_shipments_propagate_and_production_is_fixed(self):
        z = example()
        q, f, y, h = levels(z)
        f[4] += .03
        h[4, 5] += .02
        row = audit.direct(z, 0, q, f, y, h)
        self.assertTrue(row['off_q_ok'] and row['balance_ok'])
        minimum = np.asarray(row['required_floor2'])
        self.assertAlmostEqual(minimum[4, 5], .99*.03+.02)
        self.assertAlmostEqual(minimum[4, 6], .99*.03)
        self.assertAlmostEqual(row['next_required'][4][5], .99*(.99*.03+.02))
        self.assertEqual(minimum[3].sum(), 0.)
        y[4, 5] += .02
        changed = audit.direct(z, 0, q, f, y, h)
        self.assertFalse(changed['off_q_ok'])
        self.assertFalse(changed['local_ok'])
        self.assertAlmostEqual(changed['off_q_error'], .02)
        self.assertTrue(audit.direct(z, 4, q, f, y, h)['off_q_ok'])

    def test_closed_flex_and_independent_stock_ledger(self):
        z = example()
        q, f, y, h = levels(z)
        h[7, 7] = 0.
        row = audit.direct(z, 6, q, f, y, h)
        self.assertTrue(row['boundary'] and row['flow_ok'])
        h[7, 7] = -2.e-8
        self.assertFalse(audit.direct(z, 6, q, f, y, h)['flow_ok'])
        z['held2'][1, 2] += .01
        row = audit.direct(z, 6, *levels(z))
        self.assertFalse(row['balance_ok'])
        self.assertAlmostEqual(row['balance_error'], .01)
        self.assertFalse(row['local_ok'])

    def test_no_partial_bad_or_reshaped_grandchildren(self):
        z = example()
        q, f, y, h = levels(z)
        for bad in (h[2], h.ravel(), h.astype(complex), np.full((8, 8), np.nan)):
            with self.assertRaises(ValueError):
                audit.direct(z, 1, q, f, y, bad)
        for index in (-1, 8, 3., True):
            with self.assertRaises(ValueError):
                audit.direct(z, index, q, f, y, h)
