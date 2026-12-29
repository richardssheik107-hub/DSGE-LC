import unittest

import numpy as np

from scripts.lc_evidence import dispatch_industry_routing as r


class Routing(unittest.TestCase):
    def test_recovery(self):
        t = np.array([[20.,19.,20.,21.]])
        # With losses set to zero, a nonnegative one-way transfer suffices.
        R = np.array([10.,9.,10.,11.])
        C = t[0]-R
        v = np.array([2.,4.,4.])
        m = np.ones(3)
        a = np.ones((1,3))
        z = r.locate(t,[R,R,C,C],np.ones(1),v,v,m,m,a,2*a)
        self.assertLess(z['error'],1.e-9)
        self.assertTrue((np.array(z['flex'])>=0.).all())

    def test_one_extra_exit(self):
        T = np.ones(4)*100
        use = np.ones((1,3))*3
        x = np.array([3.,3.,6.])
        z,_ = r.allowance(use,T,T,x,x,np.ones(1),np.ones(1))
        self.assertAlmostEqual(z[0],2.)

    def test_shared_carry(self):
        rng = np.random.default_rng(84)
        u = rng.uniform(1.,2.,size=(30,3))
        lo,hi = np.ones(4)*10,np.ones(4)*11
        x = rng.uniform(1.5,3.,size=3)
        e,z = r.allowance(u,lo,hi,x,x+4.,np.ones(30)*.5,np.ones(30))
        for v,t in zip(u,e):
            ok,_ = r.ex.feasible(v[None],lo,hi,x-t-1.e-7,x+4.,np.array([.5]),np.ones(1))
            self.assertTrue(ok[0])
            if t>1.e-6:
                ok,_ = r.ex.feasible(v[None],lo,hi,x-t+1.e-7,x+4.,np.array([.5]),np.ones(1))
                self.assertFalse(ok[0])
