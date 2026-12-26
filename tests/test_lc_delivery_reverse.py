import unittest
from types import SimpleNamespace

import numpy as np

from scripts.lc_evidence import delivery_reverse as reverse


def example():
    p = SimpleNamespace(shock_scales=np.array([.03,.06,.09,.02]),
                        shock_persistence=np.array([.7,.6,.8,.4]),
                        gamma=np.array([1.,1.4,1.8,1.]), m_bar=.45,pj_bar=.6,
                        alpha_s=.25,alpha_c=.35,chi_j=.1,congestion=.08,
                        adjustment_c=.3,inventory_survival=.97,storage_linear=.035,
                        storage_quadratic=.45,debt_floors=(-.5,-.5,-.5))
    m = SimpleNamespace(p=p,link=0.,l=2,e=.25,late=.4,tau=.35,share=.2,kI=.7,
                        change=.2,eps=reverse.SIGNS,prob=np.full(16,1./16),
                        positive_anchor=np.ones(24),pref=.6,qref=.2)
    x = np.tile(np.r_[np.array([0.,.2,-.13,0.])*p.shock_persistence,np.zeros(23)], (16,1))
    x[:,:4] += m.eps*p.shock_scales
    x[:,[5,7,8,9,18,19]] = [.58,.5,.7,.4,.12,.55]
    levels = np.ones((16,24))
    levels[:,2] = .59+.02*m.eps[:,0]
    levels[:,4] = 1.5+.1*m.eps[:,1]
    levels[:,8] = .7+.2*m.eps[:,1]
    levels[:,9] = .6+.1*m.eps[:,2]
    levels[:,13] = 1.2+.1*m.eps[:,0]
    levels[:,17] = .31+.04*m.eps[:,1]
    levels[:,18] = .68+.03*m.eps[:,0]
    u = np.column_stack((np.log(levels),np.zeros((16,8))))

    def allocation(states, controls):
        y = np.exp(controls[:,:24])
        spot = y[:,4]
        charge = np.full(len(y),.18)
        sales = np.full(len(y),.9)
        return dict(spot=spot,consumption=y[:,7:11],shadow=y[:,11:16],shadow_due=y[:,18]-m.pref,
                    inv=y[:,17]-m.qref,pb=np.ones(len(y)),yb=spot*sales/p.alpha_s,ds=sales,
                    charge=charge,point_price=spot+m.tau*charge,c=y[:,2],U=np.full(len(y),.15))
    return SimpleNamespace(m=m,allocation=allocation),x,u


class DeliveryReverseTests(unittest.TestCase):
    def test_nonzero_shocks_queue_bond_and_two_orders(self):
        t,x,u=example()
        m,p=t.m,t.m.p
        output=reverse.reconstruct(t,x,u)
        self.assertEqual(output['status'],'compatible')
        self.assertAlmostEqual(output['z1_minus'],.2)
        self.assertAlmostEqual(output['z2_minus'],-.13)
        self.assertAlmostEqual(output['material_minus'],.45*np.exp(.2))
        self.assertEqual((output['queue_first'],output['queue_last'],output['start']),(.4,.5,.7))
        self.assertAlmostEqual(output['old_order'],(.55-(1-.4)*.58)/.4)
        future = t.allocation(x,u)
        weight_i = future['consumption'][:,1]**-p.gamma[1]
        discount = (.6*np.exp(-.13)+.1*.7+.08*(.4+.5)+.2*(.7-.5))
        discount /= weight_i@future['shadow'][:,2]/weight_i.sum()
        self.assertAlmostEqual(output['bond_price'],discount)
        self.assertAlmostEqual(output['order_shadow']+(m.e/p.inventory_survival)*output['advance_price'],
                               discount*output['order_gain'])
        self.assertAlmostEqual((1.-m.late)*output['order_shadow']+discount*output['order_continuation'],
                               p.adjustment_c*(output['order']-output['old_order']))

    def test_binding_downstream_floor_has_no_point_advance_or_stock_interval(self):
        t,x,u=example()
        x[:,13]=t.m.p.debt_floors[2]
        result=reverse.reconstruct(t,x,u)
        self.assertEqual((result['status'],result['downstream_debt']),('ineligible','at_floor'))
        self.assertGreater(result['bond_price'],0.)
        for field in ('advance_price','order_shadow','stock_lower','stock_upper'):
            self.assertIsNone(result[field])
        x[:,13]+=reverse.EPS/2
        self.assertEqual(reverse.reconstruct(t,x,u)['status'],'ambiguous')

    def test_stock_bounds_require_exact_corner_or_positive_euler_branch(self):
        interior=reverse.stock_window(.2,.4,.11,.21,.5,.2)
        self.assertAlmostEqual(interior['stock_raw_lower'],0.)
        self.assertAlmostEqual(interior['stock_upper'],1.)
        self.assertFalse(interior['stock_lower_closed'])
        corner=reverse.stock_window(0.,.4,.11,.21,.5,.2)
        self.assertTrue(corner['stock_lower_closed'])
        self.assertIsNone(corner['stock_raw_lower'])
        self.assertAlmostEqual(corner['stock_upper'],.8)
        self.assertEqual(reverse.stock_window(0.,.4,.11,1.21,.5,.2)['status'],'contradicted')
        self.assertEqual(reverse.stock_window(.2,0.,.11,.21,.5,.2)['status'],'ambiguous')
        self.assertEqual(reverse.stock_window(.2,-.1,.11,.21,.5,.2)['status'],'contradicted')

    def test_producer_debt_and_recovery_are_not_bypassed(self):
        t,x,u=example()
        x[:,12]=t.m.p.debt_floors[1]
        unknown=reverse.reconstruct(t,x,u)
        self.assertEqual(unknown['status'],'ineligible')
        self.assertIsNone(unknown['bond_price'])
        x[:,12]-=.05
        self.assertEqual(reverse.reconstruct(t,x,u)['status'],'contradicted')
        x[1,1]+=1.e-7
        with self.assertRaises(ValueError):
            reverse.reconstruct(t,x,u)

    def test_unordered_or_mismatched_collateral_support_is_rejected(self):
        t,x,u=example()
        with self.assertRaises(ValueError):
            reverse.reconstruct(t,x[::-1],u[::-1])
        u[0,4]+=.001
        with self.assertRaises(ValueError):
            reverse.reconstruct(t,x,u)


if __name__=='__main__':
    unittest.main()
