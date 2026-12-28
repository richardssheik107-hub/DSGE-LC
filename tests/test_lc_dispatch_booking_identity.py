"""Synthetic #703 booking, cash and conditional marginal tests."""
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_booking_identity as identity
from tests.test_lc_dispatch_accounts import synthetic


def cleared(offset):
    """Scale an old allocation by the price ratio, then clear static markets."""
    t, x, v, _ = synthetic(4, r=.09375)
    m, p = t.m, t.m.p
    m.flex_k = m.u
    ds = t.allocation(x, v)['ds']
    h = ds+np.resize(offset, len(ds))

    def submit():
        z = t.allocation(x, v)
        charge = .5*m.u*(ds-h)**2
        ratio = 1.+m.u*(ds-h)/z['flex_price']
        volume = ratio**p.labor_share
        aggregate = volume*(ratio/volume)**p.epsilon
        dw = z['w']*((aggregate-1.)*z['n0']+(ratio-1.)*z['nd'])
        dd = (ratio-1.)*(z['pb']*z['yb']-z['w']*z['nd'])-charge
        z['next_bonds'][:, 0] += dw/z['bond_price']
        z['next_bonds'][:, 2] += dd/z['bond_price']
        z['next_bonds'][:, 3] -= (dw+dd)/z['bond_price']
        z['raw_bond_sum'] += (dw+dd)/z['bond_price']
        z['nw'] += dw/z['w']
        z['yb'] *= volume
        z['pb'] *= ratio/volume
        z['nd'] *= ratio
        for k in ('output', 'n0', 'y0'):
            z[k] *= aggregate
        z['flex_price'] *= ratio
        z['dispatch_bill'] += charge
        z['queue_shadow'] = z['shadow_due']+ratio*(z['queue_shadow']-z['shadow_due'])
        return dict(z, booked=h.copy(), booking_cost=charge)

    z = submit()
    left, right = (z[k]**(1.-p.epsilon) for k in ('p0', 'pb'))
    weight = (1.-left)/(right-left)
    x[:, 0] = np.log(weight*(1.-p.omega_bar)/((1.-weight)*p.omega_bar))
    z = submit()
    v[:, 7] += np.log1p(z['bond_price']*z['raw_bond_sum']/z['consumption'][:, 0])
    return t, x, submit(), v, h


class BookingIdentity(TestCase):
    def test_zero_gap_nests_both_and_signed_changes_reprice_labor(self):
        for offset in ([0.], [-.001, .001]):
            t, x, z, v, h = cleared(offset)
            self.assertLess(identity.check(t, x, z, v, h), 1.e-12)
            old = t.allocation(x, v)
            self.assertTrue((old['dispatch_bill'] > 0.).all())
            np.testing.assert_allclose(z['dispatch_bill']-old['dispatch_bill'],
                                       z['booking_cost'], atol=1.e-14)
            np.testing.assert_array_equal(z['next_bonds'][:, 1], old['next_bonds'][:, 1])
            if len(offset) == 2:
                self.assertGreater(abs(old['raw_bond_sum']).max(), 1.e-8)
                self.assertLess(z['flex_price'][1], old['flex_price'][1])
                self.assertGreater(z['flex_price'][0], old['flex_price'][0])

    def test_errors_are_returned_including_double_charges_and_hidden_transfers(self):
        t, x, z, v, h = cleared([-.001, .001])
        for k in ('booked', 'booking_cost', 'flex_price', 'queue_shadow', 'ac',
                  'point_price', 'advance_price', 'nd', 'raw_bond_sum', 'spot'):
            wrong = dict(z)
            wrong[k] = z[k].copy()
            wrong[k][1] += .002
            self.assertGreater(identity.check(t, x, wrong, v, h), 1.e-4, k)
        twice = dict(z, dispatch_bill=z['dispatch_bill']+z['booking_cost'])
        self.assertGreater(identity.check(t, x, twice, v, h), 1.e-8)
        bonds = z['next_bonds'].copy()
        bonds[0, 1] += .001
        bonds[0, 2] -= .001
        self.assertGreater(identity.check(t, x, dict(z, next_bonds=bonds), v, h), 1.e-4)

    def test_conditional_derivative_uses_buyer_discount_and_native_units(self):
        m = SimpleNamespace(u=1.7, pref=2.5, p=SimpleNamespace(beta=.94, gamma=[1., 3., 2., 4.]))
        z = dict(consumption=np.array([[1., 5., 2., 3.], [3., 1., 1.5, 4.]]))
        ds = np.arange(1., 17.).reshape(2, 8)/10.
        future = np.ones((2, 8, 4))
        future[:, :, 2] = ds+.5
        h = ds.mean(axis=1)
        sdf = m.p.beta*(z['consumption'][:, 2, None]/future[:, :, 2])**2
        goal = (sdf*m.u*(h[:, None]-ds)).mean(axis=1)
        self.assertTrue((goal > 0.).all())
        optimum = np.average(ds, axis=1, weights=sdf)
        for k in (8, 16):
            prob = np.full(k, 1./k)
            f = dict(ds=np.repeat(ds, k//8, axis=1), consumption=np.repeat(future, k//8, axis=1))
            flat = {key: a.reshape(-1, *a.shape[2:]) for key, a in f.items()}
            for inputs in (f, flat):
                raw, scaled = identity.order(m, z, inputs, h, prob)
                np.testing.assert_allclose(raw, goal, atol=1.e-13)
                np.testing.assert_allclose(scaled, goal/m.pref, atol=1.e-13)
                np.testing.assert_allclose(identity.order(m, z, inputs, optimum, prob)[0], 0., atol=1.e-13)
        with self.assertRaises(ValueError):
            identity.order(m, z, f, h, np.full(16, 1./8))
        with self.assertRaises(ValueError):
            identity.order(m, z, f, h, np.full(8, 1./8))
