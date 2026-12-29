from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_arrival_model as m


class ArrivalTest(unittest.TestCase):
    def setUp(self):
        self.m = SimpleNamespace(kR=2.,kB=3.,feed0=np.array([.7,.3]),
                                 p=SimpleNamespace(beta=.98,gamma=[1.,1.,2.]))

    def node(self,dtype=float):
        buy = np.array([[1.2,.9]],dtype=dtype)
        start = np.array([[.05,.03]],dtype=dtype)
        use = np.array([[1.05,.94]],dtype=dtype)
        end = start+buy-use
        old = .5*(2*(buy-1)**2+3*end**2)@self.m.feed0
        return dict(raw_buy=buy,raw_use=use,raw_start=start,raw_end=end,raw_cost=old,
                    raw_rho=2*(buy-1.),bond_price=np.array([.8]),raw_bond_sum=np.zeros(1),
                    next_bonds=np.zeros((1,4),dtype=dtype),line_expense=old+1.,
                    cq=old+2.,dispatch_cost=old+3.)

    def test_embedding(self):
        old = self.node()
        z = m.apply_receipt(self.m,self.node(),np.array([.5]),0.)
        for k,v in old.items():
            np.testing.assert_allclose(z[k],v,atol=1.e-14)

    def test_physical_and_cash(self):
        z = m.apply_receipt(self.m,self.node(),np.array([1.]),1.)
        old = self.node()
        change = -.5*.7*(2*.2**2+3*.2**2)
        np.testing.assert_allclose(z['raw_end'],[[0.,-.01]],atol=1.e-14)
        for k in ('line_expense','cq','dispatch_cost','raw_cost'):
            self.assertAlmostEqual(float(z[k][0]-old[k][0]),change)
        np.testing.assert_allclose(z['next_bonds'],[[0.,-change/.8,0.,change/.8]])
        self.assertAlmostEqual(z['raw_bond_sum'][0],-change/.8)
        self.assertAlmostEqual(z['raw_rho'][0,0],.4)

    def test_state_derivative(self):
        z = m.apply_receipt(self.m,self.node(complex),np.array([1.12+1.e-22j]),1.)
        self.assertAlmostEqual(z['raw_end'][0,0].imag/1.e-22,1.)
        self.assertAlmostEqual(z['next_bonds'][0,1].imag/1.e-22,-.7*(2*.12+3*.12)/.8)
        self.assertEqual(z['raw_rho'][0,0].imag,0.)

    def test_common_order_uses_producer_kernel(self):
        future = dict(consumption=np.ones((8,4)),raw_rho=np.zeros((8,2)))
        future['consumption'][4:,1]=3.
        future['raw_rho'][:,0]=np.repeat([.6,-.6],4)
        r = m.posted(self.m,future)
        self.assertAlmostEqual(r[0],1.15)
        z = dict(consumption=np.ones((1,4)),q=np.ones(1),posted_sc=r)
        for scaled in (False,True):
            self.assertAlmostEqual(m.residual_post(self.m,z,future,scaled)[0],0.)
        z['posted_sc'] = np.ones(1)
        self.assertAlmostEqual(m.residual_post(self.m,z,future,False)[0],-.196)
