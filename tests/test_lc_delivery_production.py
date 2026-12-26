"""Synthetic #500 restrictions with no licensed data."""
import unittest
from types import SimpleNamespace

import numpy as np

from scripts.lc_evidence import delivery_production as pr
from tests.test_lc_delivery_reverse import example


def production():
    t,x,u=example()
    m,p=t.m,t.m.p
    p.ramp_weights=(.5,.75)
    p.depreciation=.03
    p.alpha_q=1.
    m.kR=m.kB=m.chi=m.A=1.
    m.c0=SimpleNamespace(q=.7)
    m.usable=.9
    m.mix=m.shares=np.ones(3)/3.
    m.expo=m.slopes=np.ones(3)
    m.b,m.eta=2.,4.
    x[:,[4,5,6,10]]=[.7,.55,1.3,.2]
    x[:,20:23]=1.
    t.center=x[0].copy()
    m.ded=m.tau*.55*(1-m.e+m.e/p.inventory_survival)/.7
    m.other=m.shares-m.mix*m.ded
    m.feed0=m.other[:2]*m.c0.q
    k=x[0,6]+x[0,9:11]@p.ramp_weights
    m.cscale=.7**3*2/3*k**3
    original=t.allocation
    def allocation(states,controls):
        z=original(states,controls)
        z.update(raw_rho=controls[:,22:24],raw_loss=np.zeros((len(states),2)))
        return z
    t.allocation=allocation
    return t,x,u


class ProductionTests(unittest.TestCase):
    def test_only_complete_ordered_support(self):
        t,x,u=production()
        for states,controls in [(x[:-1],u[:-1]),(x[::-1],u[::-1])]:
            with self.assertRaises(ValueError):
                pr.independent(t,states,controls)
        u[0,22]=.01
        with self.assertRaises(ValueError):
            pr.independent(t,x,u)

    def test_anchor_is_not_a_general_production_condition(self):
        t,x,u=production()
        a=pr.independent(t,x,u)
        self.assertEqual(a['anchor_status'],'compatible')
        u[:,22]=.02
        b=pr.independent(t,x,u)
        self.assertEqual(b['status'],'compatible')
        self.assertEqual(b['anchor_status'],'contradicted')
        self.assertEqual(b['equal_feed_status'],'contradicted')
        self.assertAlmostEqual(b['equal_feed_gap'],.02*b['discount'])
        x[:,25]=.03
        c=pr.independent(t,x,u)
        self.assertEqual(c['anchor_status'],'ineligible')
        self.assertEqual(c['equal_feed_status'],'ineligible')
        self.assertAlmostEqual(c['pressure_sc'],b['pressure_sc']-.03)
        u[:,22]=0.
        x[:,25]=0.
        u[:,19]=.08
        d=pr.independent(t,x,u)
        self.assertEqual(d['anchor_status'],'contradicted')
        self.assertEqual(d['equal_feed_status'],'compatible')

    def test_direct_mass_and_mismatched_reverse(self):
        t,x,u=production()
        s=pr.rev.reconstruct(t,x,u)
        expected=pr.independent(t,x,u,s)['discount']
        with self.assertRaises(ValueError):
            pr.independent(t,x,u,dict(s,bond_price=expected+.1))
        x[:,12]=t.m.p.debt_floors[1]
        r=pr.rev.reconstruct(t,x,u)
        self.assertIsNone(r['bond_price'])
        self.assertAlmostEqual(pr.independent(t,x,u,r)['discount'],expected)

    def test_more_distant_history_is_distinct(self):
        t,x,u=production()
        x[:,5]=.01
        r=pr.independent(t,x,u)
        self.assertEqual(r['status'],'compatible')
        self.assertEqual(r['history_status'],'contradicted')
        self.assertGreater(r['history_lower'],r['toll_upper'])

    def test_strict_weak_ties_singleton_and_inversion(self):
        w=pr.window(1.,1.,2.,2.)
        self.assertFalse(w['toll_lower_closed'] or w['toll_upper_closed'])
        w=pr.window(.5,1.,2.,1.)
        self.assertTrue(w['toll_lower_closed'] and w['toll_upper_closed'])
        self.assertEqual(pr.screen(dict(width=w['toll_upper']-w['toll_lower']))[0],'ambiguous')
        w=pr.window(2.,1.,1.,2.)
        self.assertEqual(pr.screen(dict(width=w['toll_upper']-w['toll_lower']))[0],'contradicted')

    def test_ore_and_capacity_failures(self):
        t,x,u=production()
        x[:,25]=1.3
        self.assertEqual(pr.independent(t,x,u)['reason'],'receipts')
        x[:,25]=0.
        x[:,6]=.1
        self.assertEqual(pr.independent(t,x,u)['reason'],'productive_ceiling')
        x[:,6]=1.3
        u[:,22]=2.5
        self.assertEqual(pr.independent(t,x,u)['status'],'contradicted')

    def test_conditional_replay_with_a_binding_own_cell(self):
        t,x,u=production()
        m=t.m
        u[:,22]=-.8
        r=pr.independent(t,x,u)
        self.assertEqual(r['status'],'compatible')
        T=.19
        R,B,K,A,lam,own,earlier=pr.recover(m,x[0],r,T,.2,np.zeros(3))
        self.assertGreater(lam[0],0.)
        self.assertEqual(lam[1:].tolist(),[0.,0.])
        self.assertAlmostEqual(own[0],m.usable*m.other[0])
        self.assertAlmostEqual(own.sum(),x[0,4]-T)
        np.testing.assert_allclose(B+R,own[:2]/m.feed0)
        self.assertGreater(min(B),-1.)
        self.assertLess(max(x[0,20:23]),K)
        self.assertAlmostEqual(earlier,(1.3/.97-.1)/.97)
        self.assertTrue(np.isfinite(A).all())


if __name__=='__main__':
    unittest.main()
