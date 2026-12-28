"""#703. One signed synthetic BOTH batch, no solved trees or archives."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scripts.lc_evidence import dispatch_booking_cost as cost, dispatch_model
from tests.test_lc_dispatch_defer_problem import factory


class BookingCostTests(unittest.TestCase):
    def setUp(self):
        self.t = t = factory()
        self.enterContext(dispatch_model.installed(t, 'both'))
        self.x = x = np.tile(t.s, (4, 1))
        self.v = v = t.start(x)
        v[:, 0] += [-.02, .015, -.01, .02]
        self.base = z = t.allocation(x, v)
        self.h = z['ds']*np.array([.8, 1.1, 1., 0.])

    def evaluate(self, h):
        with cost.installed(self.t, h) as t:
            return t.allocation(self.x, self.v)

    def test_zero_gap_preserves_every_original_key(self):
        result = self.evaluate(self.base['ds'])
        self.assertEqual(result.keys()-self.base.keys(), {'booked', 'booking_cost'})
        assert_array_equal(result['booking_cost'], np.zeros(4))
        for name, value in self.base.items():
            assert_array_equal(result[name], value, err_msg=name)

    def test_direct_technology_pricing_and_budget_changes(self):
        old, m = self.base, self.t.m
        z = self.evaluate(self.h)
        p = m.p
        excess = np.maximum(z['ds']-m.c0.flexible, 0.)
        gap = z['ds']-self.h
        bill = .5*m.u*gap**2
        price = z['spot']+m.flex_k*excess+m.u*gap
        assert_array_equal(z['booked'], self.h)
        assert_allclose(z['booking_cost'], bill)
        assert_allclose(z['dispatch_bill'], p.storage_linear*z['held']+.5*m.flex_k*excess**2+bill)
        assert_allclose(z['flex_price'], price)
        self.assertGreater(z['flex_price'][0], old['flex_price'][0])
        self.assertLess(z['flex_price'][1], old['flex_price'][1])
        revenue = price*z['ds']/p.alpha_s
        nd = p.labor_share*revenue/z['w']
        yb = p.ab*p.fixed_factor**p.phi*nd**p.labor_share*z['ds']**p.alpha_s*z['picked']**p.alpha_c
        pb = revenue/yb
        output = yb/(z['omega']*pb**-p.epsilon)
        y0 = (1.-z['omega'])*z['p0']**-p.epsilon*output
        nw = nd+y0/p.a0+z['q']/p.al
        for key, expected in dict(nd=nd, yb=yb, pb=pb, output=output, y0=y0, n0=y0/p.a0, nw=nw,
                                  queue_shadow=z['shadow_due']+p.beta*m.loss*m.pickup_r/m.late
                                  *p.alpha_c*revenue/z['picked']).items():
            assert_allclose(z[key], expected, atol=1.e-14, rtol=1.e-13)
        for key in ('spot', 'ds', 'q', 'picked', 'gate_out', 'ac', 'fee', 'point_price', 'cq'):
            assert_array_equal(z[key], old[key])
        worker = z['w']*(nw-old['nw'])
        buyer = revenue-old['pb']*old['yb']-z['w']*(nd-old['nd'])-bill
        balances = (z['next_bonds']-old['next_bonds'])*z['bond_price'][:, None]
        assert_allclose(balances, np.column_stack([worker, np.zeros(4), buyer, -worker-buyer]),
                        atol=1.e-14, rtol=0.)
        assert_array_equal(z['next_bonds'][:, 1], old['next_bonds'][:, 1])
        assert_allclose((z['raw_bond_sum']-old['raw_bond_sum'])*z['bond_price'], worker+buyer,
                        atol=1.e-14, rtol=0.)

    def test_booking_only_complex_perturbation(self):
        m = self.t.m
        step = 1.e-22
        z = self.evaluate(self.h+1j*step)
        assert_allclose(z['flex_price'].imag/step, -m.u)
        assert_allclose(z['dispatch_bill'].imag/step, -m.u*(self.base['ds']-self.h), atol=1.e-13)
        debt = (-(1.-m.p.labor_share)*m.u*self.base['ds']/m.p.alpha_s
                +m.u*(self.base['ds']-self.h))/self.base['bond_price']
        assert_allclose(z['next_bonds'][:, 2].imag/step, debt, atol=1.e-13)
        assert_array_equal(z['next_bonds'][:, 1].imag, np.zeros(4))

    def test_shape_sign_and_restoration_after_exceptions(self):
        t = self.t
        previous = t.allocation
        saved = vars(t).copy()
        for bad in (self.h[:, None], -self.h, self.h[:-1], np.full(4, np.inf)):
            with self.assertRaises(ValueError):
                self.evaluate(bad)
        with self.assertRaisesRegex(ValueError, 'marginal'):
            self.evaluate(self.base['ds']+2.*self.base['flex_price']/t.m.u)
        with cost.installed(t, self.h):
            with self.assertRaisesRegex(ValueError, 'nest'):
                self.evaluate(self.h)
            self.assertIn('booked', t.allocation(self.x, self.v))
        self.assertEqual(t.allocation, previous)
        self.assertEqual(vars(t).keys(), saved.keys())
        self.assertNotIn('booked', t.allocation(self.x, self.v))
        with self.assertRaisesRegex(ValueError, 'BOTH'):
            with cost.installed(factory(), self.h):
                self.fail('Uninstalled tree accepted')


if __name__ == '__main__':
    unittest.main()
