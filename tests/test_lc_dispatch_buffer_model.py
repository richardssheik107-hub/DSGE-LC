"""#772 synthetic finite-difference, ledger, and native tree interoperability."""
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_buffer_model as b


class Core:
    """Original-layout test tree with known production, budgets and target rows."""

    ns, nu, ix = 27,32,1
    mode,closure,extra,lam,consumption = 'near','worker',False,1.,9
    id,adjust = 6,1.
    prob = np.full(8,1./8.)

    def __init__(self):
        p = SimpleNamespace(inventory_survival=.99,storage_linear=.02,storage_quadratic=.3,
                            labor_share=.45,alpha_s=.25,alpha_c=.15,epsilon=1.8,beta=.97,
                            gamma=np.array([1.2,1.4,1.6,1.9]),labor_weight=.4,
                            labor_elasticity_power=1.2,debt_floors=(-.5,-.6,-.5,0.))
        self.m = SimpleNamespace(ns=27,nu=26,loss=.99,pickup_r=.09375,flex_k=.5,u=.5,
                                 title_excluded=0.,prob=np.full(16,1./16.),qref=2.,pref=.5,
                                 late=.25,p=p,c0=SimpleNamespace(wage=2.,output=3.))
        self.clock = self.m
        self.s = np.linspace(.01,.27,27)

    def allocation(self,x,v):
        n = len(x)
        p = self.m.p
        flex = .7+v[:,1]
        spot = 1.+v[:,0]
        assert (flex.real>0.).all()
        V = spot+.5*(flex-.5)
        wage,picked,omega = [np.full(n,y,dtype=v.dtype) for y in (1.5,.4,.75)]
        revenue = V*flex/p.alpha_s
        nd = p.labor_share*revenue/wage
        yb = nd**p.labor_share*flex**p.alpha_s*picked**p.alpha_c
        pb = revenue/yb
        p0 = wage/1.2
        output = yb*pb**p.epsilon/omega
        y0 = (1.-omega)*p0**(-p.epsilon)*output
        n0 = y0/1.2
        q = np.full(n,1.2,dtype=v.dtype)
        nw = nd+n0+q/1.4
        consumption = np.broadcast_to(np.array([.9,1.2,1.1,.8]),(n,4)).astype(v.dtype)
        debt = np.broadcast_to(np.array([.1,.15,-.49,.24]),(n,4)).astype(v.dtype)
        return dict(ds=flex,flex_price=V,spot=spot,w=wage,picked=picked,omega=omega,
                    q=q,gate_out=picked+flex,nd=nd,pb=pb,yb=yb,p0=p0,y0=y0,n0=n0,nw=nw,output=output,
                    next_bonds=debt,consumption=consumption,raw_bond_sum=np.zeros(n,dtype=v.dtype),
                    queue_shadow=1.+p.beta*.99*self.m.pickup_r/self.m.late*p.alpha_c*revenue/picked,
                    bond_price=np.full(n,.98),dispatch_bill=.01+.25*(flex-.5)**2,old_v=v.copy())

    def move(self,x,z):
        y = np.broadcast_to(x[:,None,:],(len(x),8,27)).copy()
        y[:,:,0] += z['next_bonds'][:,2,None]
        return y

    def equations(self,x,z,future,scaled):
        return z['old_v'].copy()

    def inner(self,x,v,child,scaled):
        z = self.allocation(x,v)
        p = self.m.p
        first = (1.-z['omega'])*z['p0']**(1.-p.epsilon)+z['omega']*z['pb']**(1.-p.epsilon)-1.
        labor = z['w']-p.labor_weight*z['nw']**p.labor_elasticity_power*z['consumption'][:,0]**p.gamma[0]
        y = v.copy()
        y[:,:3] = np.column_stack((first,labor,z['raw_bond_sum']))
        if scaled:
            y[:,1] /= self.m.c0.wage
            y[:,2] /= self.m.c0.output
        y[:,9] = -.15
        return y

    def residual(self,x,v,child,scaled):
        y = self.inner(x,v,child,scaled)
        debt = self.allocation(x,v)['next_bonds'][:,2]
        y[:,9] = np.maximum(y[:,9],(.5+debt)/-self.m.c0.output)
        return y


def wide(core,n=1):
    x = np.broadcast_to(np.r_[core.s,0.],(n,28)).copy()
    return x,np.zeros((n,33))


class BufferModelTests(unittest.TestCase):
    def setUp(self):
        self.core = Core()
        self.b = b.Buffer(self.core)

    def test_zero_embedding_and_no_core_mutation(self):
        x,v = wide(self.core)
        core_state = self.core.s.copy()
        future = self.b.state([v,np.zeros((8,33))])
        z = self.core.allocation(x[:,:27],v[:,:32])
        actual = self.b.allocation(x,v)
        for key in z:
            np.testing.assert_array_equal(z[key],actual[key])
        np.testing.assert_array_equal(future[1][:,:27],self.core.move(x[:,:27],z).reshape(8,27))
        np.testing.assert_array_equal(future[1][:,27],0.)
        np.testing.assert_array_equal(self.core.s,core_state)
        self.assertIs(self.b.core,self.core)
        for scaled in (False,True):
            actual = self.b.residual(x,v,scaled=scaled)
            np.testing.assert_array_equal(actual[:,:32],self.core.residual(x[:,:27],v[:,:32],None,scaled))
            self.assertEqual(actual[0,32],0.)
        self.assertEqual((self.core.ns,self.core.nu),(27,32))

    def test_positive_stock_and_exact_transaction_deltas(self):
        x,v = wide(self.core)
        x[:,27],v[:,32] = .2,.03
        old = self.core.allocation(x[:,:27],v[:,:32])
        z = self.b.allocation(x,v)
        p = self.b.m.p
        f = old['ds'][0]
        Jplus = .06
        use = .99*.2+f-Jplus
        bill = .02*Jplus+.5*.3*Jplus**2
        self.assertAlmostEqual(z['buyer_use'][0],use)
        self.assertAlmostEqual(z['buyer_fee'][0],bill)
        for key in ('q','ds','picked','gate_out','spot','dispatch_bill','flex_price'):
            np.testing.assert_array_equal(old[key],z[key])
        sales = z['pb']*z['yb']
        old_sales = old['pb']*old['yb']
        np.testing.assert_allclose(sales,z['flex_price']*use/p.alpha_s,atol=1.e-14,rtol=0.)
        np.testing.assert_allclose(z['w']*z['nd'],p.labor_share*sales,atol=1.e-14,rtol=0.)
        dw = z['w']*(z['nw']-old['nw'])/z['bond_price']
        dd = (sales-old_sales-z['w']*(z['nd']-old['nd'])-bill)/z['bond_price']
        expected = np.column_stack((dw,np.zeros(1),dd,-dw-dd))
        np.testing.assert_allclose(z['next_bonds']-old['next_bonds'],expected,atol=1.e-14,rtol=0.)
        np.testing.assert_allclose(z['raw_bond_sum'],dw+dd,atol=1.e-14,rtol=0.)
        np.testing.assert_allclose(self.b.move(x,z)[0,:,27],Jplus,atol=1.e-14,rtol=0.)
        expected = p.beta*.99*self.b.m.pickup_r/self.b.m.late*p.alpha_c*(sales-old_sales)/z['picked']
        np.testing.assert_allclose(z['queue_shadow']-old['queue_shadow'],expected,atol=1.e-14,rtol=0.)

    def test_leaf_uses_opening_stock_and_reprojects_credit(self):
        x,v = wide(self.core)
        x[:,27] = .3
        z = self.b.allocation(x,v)
        self.assertGreater(z['buyer_use'][0],z['ds'][0])
        self.assertEqual(z['buyer_stock'][0],0.)
        scaled = self.b.residual(x,v)
        raw = self.b.residual(x,v,scaled=False)
        self.assertAlmostEqual(raw[0,2],z['raw_bond_sum'][0])
        self.assertAlmostEqual(scaled[0,2]*self.b.m.c0.output,raw[0,2])
        native = self.core.residual(x[:,:27],v[:,:32],None,True)
        self.assertLess(scaled[0,9],native[0,9])
        self.assertAlmostEqual(scaled[0,9],max(-.15,(-.5-z['next_bonds'][0,2])/3.))
        self.assertEqual(raw[0,32],0.)
        v[:,32] = .04
        self.assertAlmostEqual(self.b.residual(x,v)[0,32],.04)
        self.assertAlmostEqual(self.b.residual(x,v,scaled=False)[0,32],.08)

    def test_actual_discount_and_raw_branch_consistent_with_norm(self):
        x,v = wide(self.core,n=2)
        v[:,32] = .03
        z = self.b.allocation(x,v)
        child = self.b.allocation(self.b.move(x,z).reshape(-1,28),np.zeros((16,33)))
        child['consumption'][:,2] *= np.linspace(.8,1.2,16)
        child['flex_price'][:8] *= .9
        child['flex_price'][8:] *= 1.1
        SDF = self.b.m.p.beta*(z['consumption'][:,2,None]/
                              child['consumption'][:,2].reshape(2,8))**self.b.m.p.gamma[2]
        expected = z['flex_price']+.02+.3*z['buyer_stock']-.99*(SDF*child['flex_price'].reshape(2,8)).mean(1)
        np.testing.assert_allclose(self.b.raw_gap(z,child),expected,atol=1.e-14,rtol=0.)
        full = {k:np.repeat(y,2,axis=0) for k,y in child.items()}
        np.testing.assert_allclose(self.b.raw_gap(z,full),expected,atol=1.e-14,rtol=0.)
        shaped = {k:y.reshape(2,16,*y.shape[1:]) for k,y in full.items()}
        np.testing.assert_allclose(self.b.raw_gap(z,shaped),expected,atol=1.e-14,rtol=0.)
        choose = v[:,32]<expected/.5
        self.assertEqual(np.count_nonzero(choose),1)
        np.testing.assert_allclose(self.b.equations(x,z,child)[:,-1],np.minimum(v[:,32],expected/.5))
        np.testing.assert_allclose(self.b.equations(x,z,child,False)[:,-1],np.where(choose,.06,expected))

    def test_complex_delta_and_33_control_schur_block(self):
        x,v = wide(self.core)
        x[:,27],v[:,32] = .1,.01
        step = 1.e-25
        probe = v.astype(complex)
        probe[:,32] += 1j*step
        z = self.b.allocation(x,probe)
        self.assertAlmostEqual(z['buyer_use'].imag[0]/step,-self.b.m.qref)
        self.assertAlmostEqual(self.b.move(x,z)[0,0,27].imag/step,self.b.m.qref)
        target = np.zeros((1,8,33))
        H = np.zeros((1,8,33,28))
        g,slope = self.b.block(x,v,(target,target,H))
        self.assertEqual((g.shape,slope.shape),((1,33),(1,33,28)))
        self.assertAlmostEqual(g[0,-1],-.01)
        self.assertTrue(np.isfinite(slope).all())
        v[:,32] = 2.
        with self.assertRaisesRegex(ValueError,'Positive purchased and used'):
            self.b.allocation(x,v)


if __name__ == '__main__':
    unittest.main()
