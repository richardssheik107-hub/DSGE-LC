from copy import deepcopy
import unittest
from types import SimpleNamespace

import numpy as np

from scripts.lc_evidence import dispatch_restart_joint as m


def fixture():
    def level(n):
        t=np.ones(n)
        lines=np.full((n,3),.48)
        ore=np.zeros((n,2))
        return SimpleNamespace(
            K=t, A=lines, A0=lines, E_K=.99*t, E_A=.99*lines, E_Q=.99*.225*t,
            E_R=ore, q0=.225*t, q=.225*t, T=.045*t, P=t*.6, P0=t*.6, S=t*.08,
            stock=.06*t, free0=.02*t, H=.225*t, origin=ore, ore=ore, fwd=.99*t,
            prob=t/8, r=lines*0+.5, dual=np.zeros((n,6)), X=.08*t, S0=.08*t,
            cost=.2*t, wage=t, ded=.25, mix=np.array([.4,.4,.2]),
            other=np.array([.3,.3,.15]), shares=np.array([.4,.4,.2]), usable=.875,
            kB=.35, kR=.6, feed0=np.full(2,.072), b=2, r0=.5, alpha_q=.4, al=5.,
            chi=3., k=2., adjustment_q=.15, xi=1., theta=.2, eta=4.,
            u=.7, share=.25, slopes=np.full(3,.4), cscale=.15)
    b,c=level(8),level(64)
    return b,c,m.structure(b,c)


class Joint(unittest.TestCase):
    def test_joint_jacobian(self):
        b,c,a=fixture()
        m.capacity(b,a,m.hours(m.TIMES[1]))
        x=a.x0
        l=np.zeros(a.d.shape)
        v=m.evaluate(b,a,x,l,True)
        direction=np.sin(np.arange(len(x))+.21)
        d=1.e-6*direction
        fd=(m.evaluate(b,a,x+d,l).crit-m.evaluate(b,a,x-d,l).crit)/2.e-6
        np.testing.assert_allclose(v.J@direction,fd,atol=1e-7,rtol=1e-7)
        w=np.r_[b.prob,np.repeat(b.prob*b.fwd,8)*c.prob]
        weights=w[:,None]*np.r_[np.ones(6),b.feed0]
        M=m.rowscale(weights,v.J).toarray()
        np.testing.assert_allclose(M,M.T,atol=1e-10)

    def test_parent_order(self):
        b,c,a=fixture()
        self.assertTrue(np.array_equal(a.prev@np.arange(72),np.r_[np.zeros(8),np.repeat(np.arange(8),8)]))
        c.origin[9,0]=.04
        with self.assertRaises(ValueError):
            m.structure(b,c)

    def test_toll_capacity(self):
        b,c,a=fixture()
        with self.assertRaises(ValueError):
            m.capacity(b,a,m.hours((.1,.7)))

    def test_reject_overclaim(self):
        v=m.read(m.PUBLIC)
        self.assertTrue(m.verify(v))
        for k,val in [('recovery',.02),('march_low',False)]:
            u=deepcopy(v)
            u['arms']['original'][k]=val
            with self.assertRaises(ValueError):
                m.verify(u)
