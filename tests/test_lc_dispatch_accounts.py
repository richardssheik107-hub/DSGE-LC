"""Synthetic dispatch accounts and adverse single-entry changes. No tree solve."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_accounts as ledger, live_worker_verify as worker
from tests.test_lc_live_combined_verify import system


def synthetic(n=16,r=.04,k=.6,mode='near'):
    t,x,v = system(n)
    t.mode,t.volume = mode,.2
    m,p = t.m,t.m.p
    m.pickup_r,m.flex_k = r,k
    original = t.allocation
    # Vary both order cohorts independently and straddle the excess-delivery kink.
    c1 = x[:,5]*(1.+np.linspace(-.001,.001,n))
    c2 = x[:,5]*(1.+np.linspace(.002,-.002,n))
    x[:,5],x[:,19] = c1,(1.-m.late)*c1+m.late*c2
    x[:,18] += np.linspace(-.0003,.0003,n)
    x[:,3] = np.resize([-0.02,.02],n)

    def allocation(s,u):
        z = original(s,u)
        a = p.inventory_survival
        first = (1.-m.late)*s[:,5]
        old = (s[:,19]-first)/m.late
        held,held_old = m.pickup_r*s[:,5],m.pickup_r*old
        picked = s[:,19]-held+a*held_old
        over = np.clip(z['ds']-m.c0.flexible,0.,None)
        price = z['spot']+m.flex_k*over
        bill = p.storage_linear*held+.5*m.flex_k*over**2
        # Independently derive the revised gross output from the ratio of
        # marginal costs and the ratio of actual use to invoice quantity.
        markup = price/z['spot']
        ratio = markup**p.labor_share*(picked/s[:,19])**p.alpha_c
        change = ratio*(markup/ratio)**p.epsilon
        dw = z['w']*((change-1)*z['n0']+(markup-1)*z['nd'])
        dd = (1-p.labor_share)*(markup-1)*z['yb']*z['pb']-bill
        z['next_bonds'][:,0] += dw/z['bond_price']
        z['next_bonds'][:,2] += dd/z['bond_price']
        z['next_bonds'][:,3] -= (dw+dd)/z['bond_price']
        z['raw_bond_sum'] += (dw+dd)/z['bond_price']
        z['nw'] += dw/z['w']
        z['yb'] *= ratio
        z['pb'] *= markup/ratio
        z['nd'] *= markup
        for key in ('output','n0','y0'):
            z[key] *= change
        value = p.alpha_c*price*z['ds']/(p.alpha_s*picked)
        z.update(held=held,held_old=held_old,picked=picked,plant_stock=z['physical']+held,
                 gate_out=z['ds']+picked,flex_price=price,dispatch_bill=bill,
                 queue_shadow=z['shadow_due']+p.beta*a*m.pickup_r/m.late*value)
        return z

    # Choose a synthetic taste weight and W consumption which clear the
    # price index and budgets exactly. The other equilibrium rows are not fitted.
    z = allocation(x,v)
    other,down = (z[key]**(1-p.epsilon) for key in ('p0','pb'))
    weight = (1.-other)/(down-other)
    x[:,0] = np.log(weight*(1.-p.omega_bar)/((1.-weight)*p.omega_bar))
    z = allocation(x,v)
    v[:,7] = np.log1p(z['bond_price']*z['raw_bond_sum']/z['consumption'][:,0])
    t.allocation = allocation
    return t,x,v,original


class DispatchAccounts(unittest.TestCase):
    def test_zero_nests_the_old_ledger(self):
        t,x,v,original = synthetic(r=0.,k=0.,mode='free')
        z,errors,low,*tail = ledger.controls(t,x,v)
        t.allocation = original
        before,prior,old,*other = ledger.credit.controls(t,x,v)
        self.assertTrue(set(prior)<=errors.keys())
        for key in prior:
            self.assertAlmostEqual(errors[key],prior[key],places=12)
        for key in old:
            self.assertEqual(low[key],old[key])
        for left,right in zip(tail,other,strict=True):
            np.testing.assert_array_equal(left,right)
        np.testing.assert_array_equal(z['gate_out'],before['physical_delivery'])
        np.testing.assert_array_equal(ledger.capacity(t.m,x,z),ledger.credit.capacity(t.m,x,before))
        legacy = ledger.book.detail(t,x,z)['errors']
        actual = ledger.detail(t,x,z)['errors']
        self.assertTrue(set(legacy)<=actual.keys())
        for key in legacy.keys()-set(ledger.REPLACED):
            np.testing.assert_array_equal(legacy[key],actual[key])

    def test_full_rows_cash_and_old_worker_screen(self):
        t,x,v,_ = synthetic()
        z,errors,low,pay,margin,signed = ledger.controls(t,x,v)
        self.assertLess(max(errors.values()),1.e-12)
        self.assertGreater(low['dispatch_strict'],0.)
        self.assertGreater(worker.update_strict(t,x,z,low)['strict'],0.)
        self.assertEqual((pay.shape,margin.shape,signed.shape),((16,3),(16,),(16,)))
        self.assertFalse(np.array_equal(z['physical_delivery'],z['gate_out']))
        self.assertTrue((z['flex_price']>z['spot']).any())
        self.assertTrue((z['flex_price']==z['spot']).any())
        np.testing.assert_allclose(ledger.credit.capacity(t.m,x,z)-ledger.capacity(t.m,x,z),
                                   z['dispatch_bill'],rtol=0.,atol=1.e-13)
        np.testing.assert_allclose(z['ac'],.5*t.m.p.adjustment_c*(z['c']-x[:,5])**2)
        self.assertTrue((z['dispatch_bill']>0.).all())
        self.assertLess(ledger.detail(t,x,{k:a for k,a in z.items()
                                         if k!='physical_delivery'})['acc'].max(),1.e-12)

    def test_no_arm_or_account_may_drop_a_fault(self):
        t,x,v,_ = synthetic()
        z = t.allocation(x,v)
        for key in ('held','held_old','picked','plant_stock','gate_out','flex_price',
                    'dispatch_bill','queue_shadow','physical_delivery','physical','ac',
                    'point_price','advance_price','toll','raw_bond_sum','yb','nd','nw'):
            bad = dict(z,**{key:z[key].copy()})
            bad[key][-1] += .01
            errors = ledger.detail(t,x,bad)
            self.assertGreater(errors['acc'][-1],1.e-6,key)
            self.assertLess(errors['acc'][:-1].max(),1.e-12,key)
        for j in range(4):
            bad = dict(z,next_bonds=z['next_bonds'].copy())
            bad['next_bonds'][-1,j] += .01
            raw = ledger.detail(t,x,bad)['errors']
            self.assertGreater(abs(raw['E33.budget_'+'WIDF'[j]][-1]),.001)

    def test_marginal_price_is_not_the_transfer(self):
        t,x,v,_ = synthetic()
        z = t.allocation(x,v)
        twice = dict(z,dispatch_bill=z['dispatch_bill']+(z['flex_price']-z['spot'])*z['ds'])
        np.testing.assert_array_equal(ledger.capacity(t.m,x,twice),ledger.capacity(t.m,x,z))
        self.assertGreater(ledger.detail(t,x,twice)['acc'].max(),1.e-7)
        def wrong(s,u):
            b = t0(s,u)
            fee = b['dispatch_bill']/b['bond_price']
            b['next_bonds'][:,2] += fee
            b['next_bonds'][:,3] -= fee
            b['raw_bond_sum'] += fee
            return b
        t0,t.allocation = t.allocation,wrong
        _,errors,*_ = ledger.controls(t,x,v)
        self.assertGreater(errors['credit_cash'],1.e-6)
        self.assertGreater(errors['budget'],1.e-6)

    def test_first_lot_bound_and_shocks(self):
        t,x,v,_ = synthetic(r=.25*.75)
        z,errors,low,*_ = ledger.controls(t,x,v)
        self.assertLess(max(errors.values()),1.e-12)
        self.assertGreater(low['dispatch_strict'],0.)
        saved = t.m.pickup_r
        for r,k in ((saved+1.e-5,0.),(-.001,0.),(0.,-.001),(0.,np.inf)):
            t.m.pickup_r,t.m.flex_k = r,k
            with self.assertRaises(ValueError):
                ledger.capacity(t.m,x,z)
        t.m.pickup_r,t.m.flex_k = 0.,0.
        x[0,19] = (1.-t.m.late)*x[0,5]-.001
        self.assertLess(ledger.controls(t,x,v)[2]['dispatch_strict'],0.)

    def test_old_limits_and_shadow_coordinate(self):
        t,x,v,_ = synthetic()
        x[-1,14] = 2*t.volume
        x[-1,11] = t.m.p.debt_floors[0]-.01
        real = t.allocation
        def wrong(s,u):
            z = real(s,u)
            z['shadow_due'] += .01
            z['queue_shadow'] += .01
            return z
        t.allocation = wrong
        errors = ledger.controls(t,x,v)[1]
        for key in ('shadow_control','old_limit','debt_inherited'):
            self.assertGreater(errors[key],1.e-5,key)


if __name__=='__main__':
    unittest.main()
