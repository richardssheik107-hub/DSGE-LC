import unittest

import numpy as np

from scripts.lc_evidence import dispatch_support_activity as a


def example():
    f,x,p,q = .1,.13,.525,.22
    w,y0,yb,n = 1.5,.65,.35,.14
    labor = y0/1.5+n+q/5.
    params = dict(a0=1.5,k=.75,star=.1,H=1.,phi=.15,n=.6,s=.15,epsilon=1.5,
                  ab=yb/(n**.6*f**.15*x**.1))
    return np.array([f,x,p,p,w,y0,1.,yb,yb,n,q,1.,labor,w/labor,.2]),params


class Activity(unittest.TestCase):
    def test_wage(self):
        for w in (.1,.5,1.,2.,10.):
            actual,e = a.wage(.65*w**.5,.35*w**.3)
            self.assertAlmostEqual(w,actual,places=11)
            self.assertLess(e,a.E)

    def test_original_and_scale(self):
        z,par = example()
        for scale in (.25,1.,2.5):
            point,e = a.activity(z,z[0]/scale*scale,z[1]/scale*scale,z[2],z[10],par)
            np.testing.assert_allclose(point,a.basis(z),rtol=1.e-12,atol=1.e-12)
            self.assertLess(e,a.E)

    def test_monotonic_across_kink(self):
        z,par = example()
        high = a.activity(z,.12,.10,.55,.25,par)[0]
        for f in (.07,.09,.10,.12):
            for l in (.10,.15):
                for p in (.45,.55):
                    point,e = a.activity(z,f,l,p,.22,par)
                    self.assertTrue(np.all((point-high)*[1.,-1.,-1.,-1.,1.]>=-a.E))
                    self.assertLess(e,a.E)

    def test_sibling_and_worker(self):
        z,par = example()
        siblings = np.tile(z,(8,1))
        result = a.compare(z,siblings,.1,.13,.525,.19,.22,par)
        summary = a.aggregate([result])
        self.assertEqual(sum(s['outside'] for s in summary['metrics'].values()),0)
        self.assertEqual(summary['resources']['gross']['failed'],1)
        self.assertAlmostEqual(result[2][0]-result[2][1],.19*z[14],places=12)
        siblings[-1,5] *= .5
        result = a.compare(z,siblings,.09,.13,.525,.19,.22,par)
        self.assertLess(result[0][1],0.)
        self.assertLess(result[1][1],0.)

    def test_public(self):
        self.assertEqual(a.verify(a.read(a.PUBLIC)),[64,91,256,320])
