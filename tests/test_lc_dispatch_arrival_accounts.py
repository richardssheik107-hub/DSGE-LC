"""#815. Synthetic postings, ore shadow prices, ledgers and adverse records."""
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import dispatch_arrival_accounts as audit
from tests.test_lc_dispatch_accounts import synthetic


def system(ns=28, nu=33, negative=False):
    n = 4
    core, x, v, _ = synthetic(n, r=.09375)
    m, p = core.m, core.m.p
    if ns == 28:
        x = np.column_stack([x, np.linspace(.94, 1.07, n)])
    if nu == 33:
        v = np.column_stack([v, np.linspace(1.15, .83, n)])
    v[:, 22:24] = np.linspace(-.0003, .0002, n*2).reshape(n, 2)
    if negative:
        # A small slope keeps the production plan interior while the old
        # "as if flexible" purchase and stock would both be negative.
        m.kR = .00002
        v[:, 22] = -1.2

    def allocate(s, u):
        z = core.allocation(s[:, :27], u[:, :32])
        if u.shape[1] == 33:
            z['posted_sc'] = u[:, 32]
        if s.shape[1] == 27:
            return z
        buy = z['raw_buy'].copy()
        buy[:, 0] = s[:, 27]
        end = s[:, 25:27]+buy-z['raw_use']
        fee = .5*((buy-1.)**2*m.kR+end**2*m.kB)@m.feed0
        difference = fee-z['raw_cost']
        z.update(raw_buy=buy, raw_end=end, raw_cost=fee)
        for key in ('cq', 'line_expense', 'dispatch_cost'):
            z[key] += difference
        cash = difference/z['bond_price']
        z['next_bonds'][:, 1] -= cash
        z['next_bonds'][:, 3] += cash
        z['raw_bond_sum'] -= cash
        return z

    t = SimpleNamespace(inner=core, m=m, allocation=allocate)
    # Enforce the static CES index and absorb aggregate surplus through W.
    v[:, 7] = 0.
    z = allocate(x, v)
    basic, battery = (z[key]**(1.-p.epsilon) for key in ('p0', 'pb'))
    omega = (1.-basic)/(battery-basic)
    x[:, 0] = np.log(omega*(1.-p.omega_bar)/((1.-omega)*p.omega_bar))
    z = allocate(x, v)
    v[:, 7] = np.log1p(z['raw_bond_sum']*z['bond_price']/z['consumption'][:, 0])
    return t, x, v


class ArrivalAccounts(unittest.TestCase):
    def test_all_layouts_and_base(self):
        for ns, nu in ((27,33), (28,33), (28,32), (27,32)):
            t, x, v = system(ns, nu)
            z, errors, low, pay, margin, signed = audit.controls(t, x, v)
            self.assertLess(max(errors.values()), 2.e-12)
            self.assertTrue(low['strict'] > 0. and low['dispatch_strict'] > 0.)
            self.assertEqual((pay.shape, margin.shape, signed.shape), ((4,3), (4,), (4,)))
            if ns == 27:
                previous = audit.old.controls(t.inner, x, v[:, :32])
                self.assertEqual(set(errors), set(previous[1]) | set(audit.CHECKS))
                for k in previous[1]:
                    assert_allclose(errors[k], previous[1][k], atol=1.e-13)
            else:
                assert_allclose(z['raw_buy'][:, 0], x[:, 27])
                assert_allclose(z['raw_rho'], t.m.kR*v[:, 22:24], atol=1.e-13)
                self.assertGreater(audit.old.detail(t.inner, x[:, :27], z)['acc'].min(), .001)
            if nu == 33:
                self.assertIn('posted_sc', z)
                v[:, 32] += .2
                self.assertEqual(errors, audit.controls(t, x, v)[1])

    def test_negative_virtual_receipt_and_actual_stock(self):
        t, x, v = system(negative=True)
        virtual = t.inner.allocation(x[:, :27], v[:, :32])
        self.assertTrue(np.all(virtual['raw_buy'][:, 0] < 0.))
        self.assertTrue(np.all(1.+virtual['raw_end'][:, 0] < 0.))
        z, errors, low, *_ = audit.controls(t, x, v)
        self.assertGreater(low['strict'], 0.)
        self.assertLess(max(errors.values()), 2.e-12)
        self.assertGreater((1.+z['raw_end']).min(), 0.)
        x[0, 25] = -.9
        x[0, 27] = .05
        book = audit.detail(t, x, v, t.allocation(x, v))
        self.assertLess(book['margins']['new_feed_sc'][0], 0.)
        self.assertLess(audit.controls(t, x, v)[2]['strict'], 0.)

    def test_tampering_and_control_sources(self):
        t, x, v = system()
        valid = t.allocation(x, v)
        for name, keys in dict(arrival_quantity=('raw_buy',), arrival_shadow=('raw_rho','raw_raise'),
                               arrival_balance=('raw_start','raw_end','raw_use'),
                               arrival_cost=('raw_cost','cq','line_expense','dispatch_cost'),
                               arrival_cash=('next_bonds','raw_bond_sum')).items():
            for key in keys:
                bad = dict(valid, **{key:valid[key].copy()})
                bad[key][-1] += .001
                t.allocation = lambda s,u: bad
                self.assertGreater(audit.controls(t, x, v)[1][name], 1.e-6, key)
        t.allocation = lambda s,u: valid
        u = v.copy()
        u[:, 22] += .01
        errors = audit.controls(t, x, u)[1]
        self.assertGreater(errors['arrival_shadow'], .001)
        self.assertLess(errors['arrival_quantity'], 1.e-13)
        self.assertLess(errors['arrival_cost'], 1.e-13)
        x[:, 27] += .1
        errors = audit.controls(t, x, v)[1]
        self.assertLess(errors['arrival_shadow'], 1.e-13)
        for name in ('arrival_quantity','arrival_balance','arrival_cost','arrival_cash'):
            self.assertGreater(errors[name], 1.e-6)

    def test_duals_and_cash(self):
        t, x, v = system()
        z = t.allocation(x, v)
        t.allocation = lambda s,u:z
        u = v.copy()
        u[:, 26] = .01
        errors = audit.controls(t, x, u)[1]
        self.assertGreater(min(errors['arrival_shadow'], errors['capacity']), 1.e-5)
        for j, k in enumerate('WIDF'):
            bad = dict(z, next_bonds=z['next_bonds'].copy())
            bad['next_bonds'][-1, j] += .01
            errors = audit.detail(t, x, v, bad)['errors']
            self.assertGreater(abs(errors['E33.budget_'+k][-1]), .001)
        with self.assertRaises(ValueError):
            audit.controls(t, x, v[:, :31])


if __name__ == '__main__':
    unittest.main()
