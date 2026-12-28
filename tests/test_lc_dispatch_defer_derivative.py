"""Synthetic fixed-quote checks of a single unmade-lot postponement."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scripts.lc_evidence import dispatch_defer_derivative as dd


def sample():
    p = SimpleNamespace(beta=.97, gamma=(1., .84, 1.7, .95), alpha_c=.24, alpha_s=.13,
                        ab=1.2, labor_share=.46, fixed_factor=.98, phi=.17, inventory_survival=.89)
    m = SimpleNamespace(p=p, prob=np.full(16, 1./16), qref=.81, pref=1.55, tau=.5,
                        late=.25, e=.25, loss=.89, pickup_r=.09375, flex_k=.43,
                        c0=SimpleNamespace(flexible=1.))
    t = SimpleNamespace(m=m, prob=np.full(8, 1./8))
    x = np.zeros((3, 27))
    current = np.array([.91, .86, 1.08])
    first, second = np.array([.8, 1., 1.2]), np.array([.41, .92, .88])
    x[:, 5], x[:, 19] = first, .75*first+.25*second
    move = .75*.75*first*np.array([0., .39, 1.])
    now = np.array([1.1, 1.22, .87])
    shock = np.arange(8)[None, :]/7.-.5
    later = now[:, None]*(1.18+.45*shock)
    later_value = .13+.29*shock+.06*first[:, None]
    expected = np.array([.15, 0., -.19])
    value = expected+np.mean(p.beta*(later/now[:, None])**-p.gamma[2]*later_value, axis=1)

    def date(c1, c2, defer, backlog, ds, consumption, surplus):
        L = .75*c1+.25*c2
        held, old = m.pickup_r*c1, m.pickup_r*c2
        picked = (.75-m.pickup_r)*c1+(.25+m.loss*m.pickup_r)*c2+backlog-defer
        nd = .71+.12*ds
        yb = p.ab*p.fixed_factor**p.phi*nd**p.labor_share*ds**p.alpha_s*picked**p.alpha_c
        spot = 1.02+.19*ds
        flex = spot+m.flex_k*np.maximum(ds-1., 0.)
        pb = flex*ds/(p.alpha_s*yb)
        point = p.alpha_c*pb*yb/picked-surplus
        cons = np.ones((*L.shape, 4))
        cons[..., 2] = consumption
        return dict(due=L, defer=defer, backlog=backlog, held=held, held_old=old, ds=ds, nd=nd,
                    picked=picked, yb=yb, pb=pb, spot=spot, flex_price=flex, point_price=point,
                    charge=(point-spot)/m.tau, consumption=cons)

    z = date(first, second, move, 0., np.array([.89, 1., 1.31]), now, value)
    z['c'] = current
    def repeat(a):
        return np.broadcast_to(a[:, None], later.shape).copy()
    f = date(repeat(current), repeat(first), np.zeros_like(later), repeat(move),
             1.+.3*shock+.02*first[:, None], later, later_value)
    return t, x, z, f, expected


class DeferralTests(unittest.TestCase):
    def test_three_faces_and_collateral_twins(self):
        t, x, z, f, expected = sample()
        full = {k:np.repeat(a, 2, axis=1) for k, a in f.items()}
        for children in (full, f):
            flat = {k:a.reshape(-1, *a.shape[2:]) for k, a in children.items()}
            for inp in (children, flat):
                G, errors = dd.audit(t, x, z, inp)
                assert_allclose(G, expected, atol=4.e-14, rtol=0.)
                self.assertLess(max(errors.values()), 4.e-14)
                masks = dd.faces(t.m, x, z, G)
                assert_array_equal(np.array(list(masks.values())), np.eye(3, dtype=bool))

    def test_fixed_quote_value_difference_on_both_dates(self):
        t, x, z, f, _ = sample()
        m, p = t.m, t.m.p
        G, _ = dd.audit(t, x, z, f)
        w = p.beta*(z['consumption'][:, None, 2]/f['consumption'][..., 2])**p.gamma[2]
        def gain(a, h):
            # h increases actual pickup while reducing spot purchases.
            price = a['point_price']
            change = ((1.+h/a['picked'])**p.alpha_c*(1.-h/a['ds'])**p.alpha_s-1.)
            bill = lambda s: .5*m.flex_k*np.maximum(s-m.c0.flexible, 0.)**2
            return (a['pb']*a['yb']*change+(a['spot']-price)*h
                    +bill(a['ds'])-bill(a['ds']-h))
        def net(h):
            return gain(z, -h)+(w*gain(f, h[:, None])).mean(1)
        # One-sided differences at both bounds, including the C1 cost kink.
        def diff(h):
            return (4.*net(h)-net(2.*h))/(2.*h)
        h = np.array([1., 1., -1.])*2.e-6
        assert_allclose(diff(h), -G, atol=1.e-8, rtol=0.)

    def test_feasible_quantities_do_not_excuse_wrong_face_values(self):
        t, x, z, f, _ = sample()
        shift = np.array([.34, .18, -.32])
        z['point_price'] += shift
        z['charge'] += shift/t.m.tau
        G, errors = dd.audit(t, x, z, f)
        self.assertLess(G[0], 0.)
        self.assertLess(G[1], 0.)
        self.assertGreater(G[2], 0.)
        self.assertEqual(errors['defer_box'], 0.)
        self.assertLess(errors['defer_derivative'], 1.e-12)
        for name in ('lower', 'upper', 'kkt', 'kkt_scaled'):
            self.assertGreater(errors['defer_'+name], .01)

    def test_one_bad_successor_and_corrupted_old_lot(self):
        t, x, z, f, _ = sample()
        for field, check in [('backlog', 'reversal'), ('defer', 'reversal'), ('due', 'clock'),
                             ('picked', 'cohort'), ('held_old', 'cohort'), ('nd', 'technology'),
                             ('point_price', 'price'), ('charge', 'partial'), ('ds', 'flex')]:
            with self.subTest(field=field):
                bad = deepcopy(f)
                bad[field][2, -1] += .13
                _, errors = dd.audit(t, x, z, bad)
                self.assertGreater(errors['defer_'+check], .001)
        # Replacing booked L with effective manufacturing L can invent a
        # negative original order, even at an admissible deferral.
        x[2, 19] -= z['defer'][2]/(1.-t.m.e)
        with self.assertRaises(ValueError):
            dd.audit(t, x, z, f)

    def test_no_deferral_reduces_to_the_original_buyer_values(self):
        t, x, z, f, _ = sample()
        m, p = t.m, t.m.p
        def reference(a):
            a['defer'] = a['backlog'] = 0.
            a['picked'] = a['due']-a['held']+m.loss*a['held_old']
            a['yb'] = (p.ab*p.fixed_factor**p.phi*a['nd']**p.labor_share
                       *a['ds']**p.alpha_s*a['picked']**p.alpha_c)
            a['pb'] = a['flex_price']*a['ds']/(p.alpha_s*a['yb'])
            return p.alpha_c/p.alpha_s*a['ds']*a['flex_price']/a['picked']-a['point_price']
        before, later = reference(z), reference(f)
        w = p.beta*(z['consumption'][:, None, 2]/f['consumption'][..., 2])**p.gamma[2]
        G, errors = dd.audit(t, x, z, f)
        assert_allclose(G, before-(w*later).mean(1), atol=2.e-14, rtol=0.)
        self.assertLess(errors['defer_derivative'], 1.e-12)
        cap = (1.-m.late)*(1.-m.e)*x[:, 5]
        self.assertAlmostEqual(errors['defer_kkt'], float(np.clip(-G, 0., cap).max()))

    def test_both_quantity_violations_even_when_the_price_gap_is_zero(self):
        t, x, z, f, _ = sample()
        for a in (z, f):
            a['point_price'] = t.m.p.alpha_c*a['pb']*a['yb']/a['picked']
            a['charge'] = (a['point_price']-a['spot'])/t.m.tau
        z['defer'] += np.array([-.04, 0., .03])
        G, errors = dd.audit(t, x, z, f)
        assert_array_equal(G, np.zeros(3))
        self.assertAlmostEqual(errors['defer_box'], .04)
        self.assertAlmostEqual(errors['defer_reversal'], .04)
        self.assertGreater(errors['defer_kkt_scaled'], .01)

    def test_invalid_kernel_or_missing_address(self):
        t, x, z, f, _ = sample()
        for bad in ({k:a[:, :-1] for k, a in f.items()}, dict(f, pb=f['pb'][:1])):
            with self.assertRaises(ValueError):
                dd.audit(t, x, z, bad)
        t.prob[0] += .01
        with self.assertRaises(ValueError):
            dd.audit(t, x, z, f)
