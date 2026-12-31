from copy import deepcopy
from unittest import TestCase
import numpy as np

from scripts.lc_evidence import dispatch_restart_supply as s


def example():
    n=8
    vec=np.ones(n)
    lines=np.ones((n,3))
    return s.SimpleNamespace(
        K=vec, A=lines*.5, A0=lines*.5, E_K=vec, E_A=lines*.5,
        ded=.25, mix=np.array([.4,.4,.2]), other=np.array([.3,.3,.15]),
        shares=np.array([.4,.4,.2]), b=2., alpha_q=.25, r0=.5,
        slopes=np.ones(3)*.25, T=vec*.07, usable=.9,
        kB=.3, kR=.6, origin=lines[:,:2]*0., E_R=lines[:,:2]*0.,
        feed0=np.array([.1,.1]), eta=4, chi=3., cscale=.15, H=vec*.28,
        q0=vec*.28, E_Q=vec*.27, fwd=.99*vec, cost=vec*.2, wage=vec,
        stock=vec*.03, free0=vec*.02, share=.25, u=.8, theta=.25, xi=2.,
        al=5., adjustment_q=.15, k=2.)


class RestartSupply(TestCase):
    def test_archive(self):
        o=s.read(s.PUBLIC)
        self.assertTrue(s.verify(o))
        for key,value in [('origin',1.e-5),('n',63)]:
            u=deepcopy(o)
            u['arms']['original'][1][key]=value
            with self.assertRaises(ValueError):
                s.verify(u)
        u=deepcopy(o)
        u['arms']['pool'][1]['time'][0]['plan']['parents_rejected']=7
        with self.assertRaises(ValueError):
            s.verify(u)

    def test_public_counts_only(self):
        u=deepcopy(s.read(s.PUBLIC))
        u["arms"]["original"][0]["time"][0]["plan"]["plan_per_previous"]=[1.,2.]
        with self.assertRaises(ValueError):
            s.verify(u)

    def test_cost_inverse(self):
        a=example()
        inc=np.linspace(-.04,.08,8)
        v=s.curve(a,inc)
        out=s.inverse(a,v.Q)
        np.testing.assert_allclose(out.inc,inc,atol=1.e-10)
        np.testing.assert_allclose(out.price-out.flex,a.k*(v.Q-a.H),atol=1.e-10)
        np.testing.assert_allclose(a.kR*(out.buy-1)+a.kB*(out.store-1),a.E_R,atol=1.e-10)
        self.assertTrue(np.all(np.diff(out.price)>0))

    def test_allocation_and_bounds(self):
        a=example()
        a.T[:]=.2
        with self.assertRaises(ValueError):
            s.curve(a,a.K,.5)
        with self.assertRaises(ValueError):
            s.curve(a,a.K,0.)
        a.T[:]=.07
        with self.assertRaises(ValueError):
            s.inverse(a,10*a.K)
        a.A0[:]=4.
        with self.assertRaises(ValueError):
            s.time_certificate(a,1.)

    def test_time_order_and_caps(self):
        a=example()
        s.time_certificate(a,31/28)
        inc=np.linspace(-.05,.5,8)
        base=s.curve(a,inc)
        daily=s.curve(a,inc,31/28)
        self.assertTrue(np.all(daily.Q>=base.Q-1.e-12))
        self.assertTrue(np.all(daily.r<=a.usable))
        self.assertTrue(np.any(daily.mult>0))
        self.assertTrue(np.all((a.usable-daily.r)*daily.mult<1.e-12))
