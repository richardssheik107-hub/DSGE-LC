"""Synthetic #772 ledgers. Revalue the #606 quantities by ratios, without a solve."""
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_buffer_accounts as ledger
from tests.test_lc_dispatch_accounts import synthetic


def system(n=8,zero=False,terminal=False):
    core,s,u,_ = synthetic(n,r=.09375)
    m,p = core.m,core.m.p
    start = np.zeros(n) if zero else np.linspace(.0001,.001,n)
    end = np.zeros(n) if zero or terminal else start[::-1].copy()
    x = np.column_stack((s,start))
    v = np.column_stack((u,end/m.qref))

    def allocation(state,control):
        z = core.allocation(state[:,:27],control[:,:32])
        J,B = state[:,27],m.qref*control[:,32]
        fee = p.storage_linear*B+.5*p.storage_quadratic*B**2
        # At the same purchase price, downstream revenue is proportional
        # to usage. Both labor and flexible input enter the technology.
        ratio = 1.+(.99*J-B)/z['ds']
        production = ratio**(p.labor_share+p.alpha_s)
        scale = production*(ratio/production)**p.epsilon
        dw = z['w']*((scale-1.)*z['n0']+(ratio-1.)*z['nd'])
        dd = (1.-p.labor_share)*(ratio-1.)*z['yb']*z['pb']-fee
        z['next_bonds'][:,0] += dw/z['bond_price']
        z['next_bonds'][:,2] += dd/z['bond_price']
        z['next_bonds'][:,3] -= (dd+dw)/z['bond_price']
        z['raw_bond_sum'] += (dd+dw)/z['bond_price']
        z['nw'] += dw/z['w']
        z['yb'] *= production
        z['pb'] *= ratio/production
        z['nd'] *= ratio
        for key in ('output','n0','y0'):
            z[key] *= scale
        z['queue_shadow'] = z['shadow_due']+ratio*(z['queue_shadow']-z['shadow_due'])
        z.update(buyer_open=J,buyer_stock=B,buyer_use=ratio*z['ds'],buyer_fee=fee)
        return z

    if not zero:
        # Recover a stock-specific taste weight from the static price
        # index and set worker consumption to clear the residual budget.
        v[:,7] = 0.
        z = allocation(x,v)
        a,b = (z[k]**(1.-p.epsilon) for k in ('pb','p0'))
        omega = (1.-b)/(a-b)
        x[:,0] = np.log(omega*(1.-p.omega_bar)/(p.omega_bar*(1.-omega)))
        z = allocation(x,v)
        v[:,7] = np.log1p(z['bond_price']*z['raw_bond_sum']/z['consumption'][:,0])
    t = SimpleNamespace(core=core,m=m,nu=33,ns=28,delta=.99,allocation=allocation)
    return t,x,v


class BufferAccounts(unittest.TestCase):
    def test_zero_nesting(self):
        t,x,v = system(zero=True)
        z,errors,low,*tail = ledger.controls(t,x,v)
        before,prior,minimum,*other = ledger.old.controls(t.core,x[:,:27],v[:,:32])
        self.assertEqual(set(errors),set(prior)|{'buyer_control'})
        for k in prior:
            self.assertAlmostEqual(errors[k],prior[k],places=13)
        self.assertEqual(low,minimum)
        for a,b in zip(tail,other,strict=True):
            np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(z['ds'],z['buyer_use'])
        np.testing.assert_array_equal(ledger.capacity(t.m,x,z),ledger.old.capacity(t.m,x[:,:27],before))

    def test_nonzero_buffer_and_terminal_consumption(self):
        for terminal in (False,True):
            t,x,v = system(terminal=terminal)
            z,errors,low,pay,margin,signed = ledger.controls(t,x,v)
            self.assertLess(max(errors.values()),1.e-12)
            self.assertGreater(min(low.values()),0.)
            self.assertGreater(ledger.update_strict(t,x,z,low)['strict'],0.)
            self.assertEqual((pay.shape,margin.shape,signed.shape),((8,3),(8,),(8,)))
            np.testing.assert_allclose(z['gate_out'],z['ds']+z['picked'],atol=1.e-13,rtol=0.)
            self.assertTrue(np.any(z['buyer_use']>z['ds']))
            if terminal:
                self.assertTrue(np.all(z['buyer_stock']==0.))
                self.assertTrue(np.all(z['buyer_use']>z['ds']))
            else:
                self.assertTrue(np.any(z['buyer_use']<z['ds']))
                self.assertTrue(np.all(z['buyer_fee']>0.))
            old = ledger.old.detail(t.core,x[:,:27],z)['errors']
            new = ledger.detail(t,x,z)['errors']
            for key in old.keys()-set(ledger.REPLACED):
                np.testing.assert_array_equal(old[key],new[key])
            for key in ('E33.budget_D','bond_ledger','E38.final_resources_redundant_audit'):
                np.testing.assert_allclose(new[key]-old[key],z['buyer_fee']*(-1. if key.startswith('E38') else 1.),
                                           atol=1.e-13,rtol=0.)

    def test_single_wrong_lot_or_cash_entry(self):
        t,x,v = system()
        z = t.allocation(x,v)
        for k in (*ledger.BUYER,'ds','held','held_old','client','earmarked','physical','plant_stock',
                  'inv','picked','gate_out','dispatch_bill','queue_shadow','flex_price','toll','batch_new'):
            bad = dict(z,**{k:z[k].copy()})
            bad[k][-1] += .001
            error = ledger.detail(t,x,bad)['acc']
            self.assertTrue(error[-1]>1.e-6 and max(error[:-1])<1.e-12,k)
        for j,owner in enumerate('WIDF'):
            bad = dict(z,next_bonds=z['next_bonds'].copy())
            bad['next_bonds'][-1,j] += .01
            error = ledger.detail(t,x,bad)['errors']['E33.budget_'+owner]
            self.assertGreater(abs(error[-1]),.001)

    def test_missing_or_duplicate_buyer_cost(self):
        t,x,v = system()
        allocation = t.allocation
        for factor in (-1.,1.):
            def wrong(a,b):
                z = allocation(a,b)
                fee = factor*z['buyer_fee']/z['bond_price']
                z['next_bonds'][:,2] += fee
                z['next_bonds'][:,3] -= fee
                z['raw_bond_sum'] += fee
                return z
            t.allocation = wrong
            errors = ledger.controls(t,x,v)[1]
            for key in ('credit_cash','ledger','budget'):
                self.assertGreater(errors[key],1.e-6)

    def test_separate_buyer_control_and_floors(self):
        t,x,v = system()
        z = t.allocation(x,v)
        t.allocation = lambda a,b:z
        v[:,-1] += .01
        errors = ledger.controls(t,x,v)[1]
        self.assertGreater(errors['buyer_control'],.009)
        self.assertLess(errors['capacity'],1.e-12)
        t,x,v = system()
        x[-1,27] = -.0001
        v[-1,32] = -.0005
        rows = ledger.detail(t,x,t.allocation(x,v))['errors']
        self.assertLess(rows['buyer_floor'][-1],0.)
        self.assertLess(rows['buyer_floor_scaled'][-1],0.)
        with self.assertRaises(ValueError):
            ledger.controls(t,x,v[:,:32])
        with self.assertRaises(ValueError):
            ledger.controls(t,x[:,:27],v)
        with self.assertRaises(ValueError):
            ledger.detail(t,x,dict(z,buyer_use=np.zeros(len(x))))

    def test_held_is_never_usable_input(self):
        t,x,v = system()
        z = t.allocation(x,v)
        bad = dict(z,buyer_use=z['buyer_use']+z['held'])
        rows = ledger.detail(t,x,bad)['errors']
        np.testing.assert_allclose(rows['joint_material'],-z['held'],rtol=0.,atol=1.e-13)
        np.testing.assert_allclose(rows['buyer_balance'],-z['held'],rtol=0.,atol=1.e-13)
        np.testing.assert_array_equal(ledger.capacity(t.m,x,dict(z,buyer_fee=2.*z['buyer_fee'])),
                                      ledger.capacity(t.m,x,z))


if __name__=='__main__':
    unittest.main()
