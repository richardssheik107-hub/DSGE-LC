"""Independent local cash-flow tests. All levels, order cohorts and signs are synthetic."""
from copy import deepcopy
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scripts.lc_evidence import dispatch_derivative as audit, dispatch_model as model


def design(r=.09, k=.7):
    p = SimpleNamespace(alpha_c=.15, alpha_s=.21, adjustment_c=.31, storage_linear=.047,
                        gamma=(1.1, .8, 1.7, 1.2), beta=.96, inventory_survival=.89,
                        labor_share=.45, ab=1.1, fixed_factor=1., phi=.1, epsilon=1.4, a0=1., al=1.)
    return SimpleNamespace(nu=26, late=.25, e=.25, loss=p.inventory_survival, tau=.5, share=.27,
                           pref=.87, c0=SimpleNamespace(spot=1.21, flexible=1.), p=p,
                           pickup_r=r, flex_k=k, prob=np.full(16, 1./16.))


def nodes(m, c1, c2, shock):
    """Use the candidate recovery on an arbitrary nonstationary 16-way tree."""
    p = m.p
    n = len(c1)
    x = np.zeros((n, 27))
    x[:, 5] = c1
    x[:, 19] = (1.-m.late)*c1 + m.late*c2
    spot, ds = 1.05+.08*shock, 1.+.12*shock
    charge, rush = .15-.06*shock, .22+.06*shock
    point = spot+m.tau*charge
    c = .87+.22*shock
    ones = np.ones(n)
    revenue = spot*ds/p.alpha_s
    z = dict(spot=spot, ds=ds, c=c, q=1.8*ones, due=x[:, 19], nd=p.labor_share*revenue,
             w=ones, nw=2.*ones, pb=ones, yb=revenue, p0=ones, omega=.4*ones, bond_price=.97*ones,
             next_bonds=np.zeros((n, 4)), raw_bond_sum=np.zeros(n), physical=.2*ones,
             consumption=np.column_stack([ones, 1.+.08*shock, 1.12-.17*shock, 1.+.07*shock]),
             shadow_due=.23*shock, charge=charge, U=rush, ac=.5*p.adjustment_c*(c-c1)**2,
             point_price=point, advance_price=point-m.share*rush+p.storage_linear)
    return x, model.adapt(m, x, z)


def children(m, x, z):
    signs = np.array(list(product((-1., 1.), repeat=4)))
    shock = signs @ np.array([.53, -.31, .19, .08])
    X, flat = nodes(m, np.repeat(z['c'], 16), np.repeat(x[:, 5], 16),
                    np.tile(shock, len(x))+.26*np.repeat(z['shadow_due'], 16))
    f = {k: v.reshape(len(x), 16, *v.shape[1:]) for k, v in flat.items()}
    return X, flat, f


def example(m):
    x, z = nodes(m, np.array([.4, .92, 1.15]), np.array([1.02, .83, .64]), np.array([-1., 0., 1.]))
    return x, z, *children(m, x, z)


def discount(m, z, f):
    return m.p.beta*(z['consumption'][:, None, 2]/f['consumption'][:, :, 2])**m.p.gamma[2]


def conditions(m, x, z, f, scaled):
    # The unmodified two dated rows from reserved.conditions serve as the nesting control.
    p, l = m.p, m.late
    w = discount(m, z, f)/16.
    legacy = np.zeros((len(x), 26))
    marginal = p.alpha_c*f['pb']*f['yb']/f['due']-(1.-m.e)*f['point_price']
    legacy[:, 20] = z['shadow_due']+m.e*z['advance_price']/m.loss-(w*marginal).sum(1)
    legacy[:, 5] = (p.adjustment_c*(z['c']-x[:, 5])-(1.-l)*z['shadow_due'] -
                    (w*(l*f['shadow_due']+p.adjustment_c*(f['c']-z['c'][:, None]))).sum(1))
    if scaled:
        legacy[:, 5] /= m.c0.spot
        legacy[:, 20] /= m.pref
    actual = model.conditions(m, lambda *_: legacy.copy().ravel(), x, z, f, scaled, None)
    return actual.reshape(len(x), 26), legacy


def slope(fun, h=2.e-5):
    return (fun(h)-fun(-h))/(2.*h)


def smooth_slope(fun):
    return (4.*slope(fun, 1.e-4)-slope(fun, 2.e-4))/3.


def revenue(z, new_input, elasticity):
    return z['pb']*z['yb']*((new_input/z['picked'])**elasticity-1.)


class DispatchTest(unittest.TestCase):
    def test_signed_children_scaling_and_legacy_nesting(self):
        for r, k in ((0., 0.), (0., .7), (.09, 0.), (.09, .7), (.1875, .7)):
            m = design(r, k)
            x, z, _, _, f = example(m)
            for scaled in (False, True):
                with self.subTest(r=r, k=k, scaled=scaled):
                    eq, old = conditions(m, x, z, f, scaled)
                    errors = audit.check(m, x, z, f, eq, scaled)
                    self.assertLess(max(errors.values()), 5.e-13)
                    if not r:
                        assert_array_equal(eq, old)
                        assert_array_equal(z['queue_shadow'], z['shadow_due'])
                        assert_array_equal(z['picked'], z['due'])

    def test_static_flexible_input_both_sides_and_kink(self):
        m = design()
        _, z, *_ = example(m)
        def cost(h):
            ds = z['ds']+h
            sales = z['pb']*z['yb']*((ds/z['ds'])**m.p.alpha_s-1.)
            return z['spot']*ds+.5*m.flex_k*np.maximum(ds-m.c0.flexible, 0.)**2-sales
        # At the activation point the quadratic cost is C1. Remove the O(h) term.
        assert_allclose(2*slope(cost, 1.e-5)-slope(cost), 0., atol=2.e-9, rtol=0.)

    def test_due_shadow_and_joint_order_against_two_date_cash_flows(self):
        for r in (0., .09, .1875):
            m = design(r)
            x, z, X, child, f = example(m)
            _, _, ff = children(m, X, child)
            eq, _ = conditions(m, x, z, f, False)
            next_eq, _ = conditions(m, X, child, ff, False)
            p, l, a = m.p, m.late, m.loss
            one, two = discount(m, z, f), discount(m, child, ff)
            def due_cost(h):
                # Increase next due keeping the first-order cohort fixed.
                D = f['picked']+h+a*r*h/l
                net = (1.-m.e)*h*f['point_price']-revenue(f, D, p.alpha_c)
                return m.e*h*z['advance_price']/a+(one*net).mean(1)
            assert_allclose(eq[:, 20]-z['queue_shadow'], smooth_slope(due_cost), atol=3.e-9, rtol=0.)

            def order_cost(h):
                # Actual order perturbed once, taking both future prices and SDFs as given.
                now = .5*p.adjustment_c*(z['c']+h-x[:, 5])**2
                now += m.e*(1.-l)*h*z['advance_price']/a
                new = f['picked']+(1.-l)*h-r*h
                day1 = (.5*p.adjustment_c*(f['c']-z['c'][:, None]-h)**2+p.storage_linear*r*h
                        +(1.-m.e)*(1.-l)*h*f['point_price']+m.e*l*h*f['advance_price']/a
                        -revenue(f, new, p.alpha_c))
                later = ff['picked']+l*h+a*r*h
                day2 = (1.-m.e)*l*h*ff['point_price']-revenue(ff, later, p.alpha_c)
                return now+(one*(day1+(two*day2).mean(1).reshape(one.shape))).mean(1)
            eliminated = (eq[:, 5]+(1.-l)*eq[:, 20]
                          +l*(one*next_eq[:, 20].reshape(one.shape)).mean(1))
            assert_allclose(eliminated, smooth_slope(order_cost), atol=3.e-9, rtol=0.)

    def test_corruption_and_incomplete_kernel(self):
        m = design()
        x, z, _, _, f = example(m)
        eq, _ = conditions(m, x, z, f, True)
        for j, field in ((5, 'dispatch_order'), (20, 'dispatch_queue')):
            bad = eq.copy()
            bad[1, j] += .25
            self.assertAlmostEqual(audit.check(m, x, z, f, bad, True)[field], .25)
        for field, label in (('queue_shadow', 'shadow'), ('picked', 'pickup'),
                             ('dispatch_bill', 'costs'), ('flex_price', 'prices'), ('pb', 'flex')):
            bad = deepcopy(f)
            bad[field][-1, -1] += .1
            self.assertGreater(audit.check(m, x, z, bad, eq, True)['dispatch_'+label], 1.e-5)
        with self.assertRaises(ValueError):
            audit.check(m, x, z, {k: v[:, ::2] for k, v in f.items()}, eq, True)
        with self.assertRaises(ValueError):
            audit.check(m, x, z, f, eq[:, :25], True)
