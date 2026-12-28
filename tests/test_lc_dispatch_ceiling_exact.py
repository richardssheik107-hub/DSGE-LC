import itertools
import unittest
from fractions import Fraction
import numpy as np
from scripts.lc_evidence import dispatch_ceiling_exact as p


class CovarianceProof(unittest.TestCase):
    def test_all_discrete_points_and_noncentered_input(self):
        rng=np.random.default_rng(20261228)
        v=[tuple(tuple(map(p.exact,r)) for r in rng.normal(size=(4,2))) for _ in range(5)]
        a=p.check(v,.22,[-2.,0.,5.,1.,3.])
        self.assertEqual(a,p.check(v,.22,[10.,12.,17.,13.,15.]))
        for rows in itertools.product(*v):
            self.assertLessEqual(p.cov(rows),a)
        self.assertGreaterEqual(p.exact(p.upward(a)),a)
        self.assertGreaterEqual(p.exact(p.upward(-a)),-a)

    def test_negative_slope_and_extra_axes(self):
        row=dict(unchanged=[0.,0.],radii=[1.,2.],slope=[[1.,0.],[-1.,0.]],
                 response={'nearest':{'unit_control':[.5,-.2]}})
        v,x=p.projection(row)
        self.assertEqual(x,(Fraction(1,2),Fraction(-1,2)))
        self.assertEqual(p.check([v,v],0.,[0.,0.]),0.)
        expanded=p.expand(v,Fraction(1,4))
        self.assertEqual(len(expanded),16)
        self.assertEqual(p.check([expanded,expanded],0.,[0.,0.]),Fraction(1,16))

    def test_frozen_negative_covariance(self):
        t=[(-1,1),(1,-1)]
        self.assertEqual(p.check([[x]*4 for x in t],0.,[-2.,2.]),-1)
        self.assertEqual(p.cov(t),-1)
        with self.assertRaises(ValueError):
            p.check([t,t],0.,[0.,0.])
