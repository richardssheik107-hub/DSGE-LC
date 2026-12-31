"""Portable #1015 tests, including synthetic inputs independent of the market."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_restart_rank as m


def level(n):
    u=np.ones(n)
    l=np.full((n,3),.48)
    return SimpleNamespace(
        K=u,A=l,A0=l,E_K=.99*u,E_A=.99*l,E_Q=.99*.225*u,
        E_R=np.zeros((n,2)),q0=.225*u,q=.225*u,T=.045*u,P=u*.6,P0=u*.6,S=u*.08,
        stock=.06*u,free0=.02*u,H=.225*u,origin=np.zeros((n,2)),ore=np.zeros((n,2)),
        fwd=.99*u,prob=u/8,r=l*0+.5,dual=np.zeros((n,6)),X=.08*u,S0=.08*u,
        cost=.2*u,wage=u,ded=.25,mix=np.array([.6,.2,.2]),
        other=np.array([.3,.3,.15]),shares=np.array([.45,.35,.2]),usable=.875,
        kB=.35,kR=.6,feed0=np.full(2,.072),b=2,r0=.5,alpha_q=.4,al=5.,
        chi=3.,k=2.,adjustment_q=.15,xi=1.,theta=.2,eta=4.,
        u=.7,share=.25,slopes=np.full(3,.4),cscale=.15)


class LocalRank(unittest.TestCase):
    def test_dates_and_order_slots(self):
        b=level(8)
        h,mix=m.design(b,[20.,1.,1.])
        np.testing.assert_allclose(30*h[0],[20.5,20.,19.5])
        np.testing.assert_allclose(30*h[8:],31.)
        np.testing.assert_allclose(mix[7],b.mix)
        np.testing.assert_allclose(mix[8],[.61,.20,.19])
        np.testing.assert_allclose(b.mix,[.6,.2,.2])
        with self.assertRaises(ValueError):
            m.design(b,[20.,0.,20.])

    def test_active_floor_and_tangent(self):
        b,c=level(8),level(64)
        b.T[:]=.080
        model=m.Block(b,c)
        theta=np.array([20.,0.,0.])
        v=model.solve(*m.design(b,theta))
        self.assertGreater(v.face.sum(),0)
        J=m.tangent(model,theta,v)
        for step in np.eye(3):
            def obs(t):
                u=model.solve(*m.design(b,theta+t*step),start=v.x)
                self.assertTrue(np.array_equal(u.face,v.face))
                return m.observables(model,u.x,u.mix)
            np.testing.assert_allclose((obs(.001)-obs(-.001))/.002,J@step,atol=1.e-8,rtol=0.)

    def test_no_change_in_total_at_fixed_controls(self):
        b,c=level(8),level(64)
        model=m.Block(b,c)
        a,z=[m.observables(model,model.x0,m.design(b,[20.,0.,d])[1]) for d in (0.,1.)]
        np.testing.assert_allclose(a[:,:2],z[:,:2],atol=1.e-14,rtol=0.)
        self.assertTrue(np.all(z[:,2:]>a[:,2:]))

    def test_wide_rank(self):
        v=m.stats(np.array([[[1.,0.,0.],[0.,1.,0.]]]))
        self.assertEqual(v['rank'],[2,2])
        self.assertIsNone(v['condition'])
        self.assertEqual(v['smin'],[0.,0.])

    def test_inward_boundary(self):
        J=np.array([[1.,0.,0.],[0.,1.,-1.],[0.,0.,.01]])
        a,r=m.displacement(J)
        u,s=m.displacement(J,True)
        np.testing.assert_allclose(a,[0.,1.])
        np.testing.assert_allclose(u,[-.4,.8])
        self.assertLess(r,s)

    def test_summary(self):
        r=m.read(m.PUBLIC)
        self.assertTrue(m.verify(r))
        bad=deepcopy(r)
        bad['result']['points'][1]['binding']=[8,8,8]
        with self.assertRaises(ValueError):
            m.verify(bad)
        bad.pop('seal')
        bad['seal']=m.joint.supply.RUN.canonical(bad)
        with self.assertRaises(ValueError):
            m.verify(bad)
