import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import dispatch_support_usage as u


class UseTests(unittest.TestCase):
    def test_prefix(self):
        # No scale can draw 0.101 in February and replenish only 0.108 in March.
        H = u.bounds([100.,90.,100.,90.],0.)
        lo,hi = u.scale_interval([.101,-.108,.01],H,2)
        self.assertGreater(lo,hi)
        lo,hi = u.scale_interval([.08,-.12,.01],H,3)
        self.assertLess(lo,hi)

    def test_shared_endpoint(self):
        # Each adjacent pair permits the scale, but they use opposite February endpoints.
        H = np.array([[1.,1.],[.8,1.],[.9,.9],[.9,.9]])
        gaps = [.12,-.01,-.3]
        low,high = u.scale_interval(gaps,H,2)
        self.assertGreater(low,1.)
        self.assertEqual(high,np.inf)

    def test_direct_program(self):
        rng = np.random.default_rng(987)
        for _ in range(60):
            values = rng.uniform(.6,1.4,4)
            H = u.bounds(values,.01)
            g = rng.uniform(-.1,.1,3)
            lo,hi = u.scale_interval(g,H,3)
            I = np.eye(5)
            T,J = I[0],I[1:]
            M = np.vstack((J-H[:,1,None]*T,H[:,0,None]*T-J,J[1:]-u.A*J[:-1]))
            r = np.r_[np.zeros(8),-g]
            test = linprog(T,A_ub=M,b_ub=r)
            self.assertEqual(test.success,lo<=hi)
            if test.success:
                self.assertAlmostEqual(test.fun,lo,places=7)
                upper = linprog(-T,A_ub=M,b_ub=r)
                if np.isfinite(hi):
                    self.assertAlmostEqual(-upper.fun,hi,places=7)
                else:
                    self.assertEqual(upper.status,3)

    def test_minimum(self):
        par = dict(a0=1.5,k=.8,star=.1,H=1.,phi=.15,ab=1.8)
        for f in (.09,.11):
            d = u.floors(f,.1,1.3,.18,.24,.35,.2,par)
            self.assertGreater(d[1],d[0])
            pi = u.wt.effective(1.3,f,par)
            for i,z in enumerate(d):
                low = u.remaining(z,pi,.1,.24,.35,par)
                high = u.remaining(z+2*u.EPS,pi,.1,.24,.35,par)
                self.assertLess(low,i*.036)
                self.assertGreater(high,i*.036)

    def test_public(self):
        self.assertEqual(len(u.verify(u.read(u.PUBLIC))),4)
