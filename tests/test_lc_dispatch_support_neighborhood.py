"""Synthetic tests for the two binding commercial holders, no private inputs."""
import itertools
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_support_neighborhood as m


class Neighborhood(unittest.TestCase):
    def test_margin(self):
        a = np.array([[-1.,2.,0.]])
        b = np.array([[.5,3.,0.]])
        np.testing.assert_equal(m.advantage(a,b)[0],[[.5,1.5],[-1.,5.]])

    def test_joint(self):
        a = np.array([1.,.9])
        d = np.random.default_rng(968).normal(size=(18,2))
        f,r = m.box(a,d)
        corners = np.array(list(itertools.product((-1.,1.),repeat=9)))
        for i,h in enumerate(m.g.STEPS):
            actual = (a+h*(corners@d[i::2])).min(0)
            np.testing.assert_allclose(actual,f[i])
            np.testing.assert_allclose((1-h/r[i])*a,actual)

    def test_nonpositive(self):
        f,r = m.box(np.ones(2),np.full((18,2),200.))
        self.assertTrue(np.all(f[0]<0) and np.all(f[1]>0))

    def test_kernel(self):
        rng = np.random.default_rng(968)
        a,b = np.exp(rng.normal(size=(2,585)))
        c = np.exp(rng.normal(size=(584,3)))
        gamma = np.array([2.,2.,2.])
        da,db = rng.normal(size=(2,4,585))
        dc = rng.normal(size=(4,584,3))
        dg = rng.normal(size=(4,3))
        first = m.analytic(a,b,c,gamma,da,db,dc,dg)
        h = 1.e-22j
        z,_,_ = m.measure(a*np.exp(h*da),b*np.exp(h*db),c*np.exp(h*dc),gamma+h*dg)
        for x,y in zip(first,z):
            np.testing.assert_allclose(x,y.imag/h.imag,atol=1.e-12)

    def test_mass(self):
        z = np.ones((1,585))
        cc = np.random.default_rng(968).uniform(.3,.7,(1,584,3))
        a,_,_ = m.measure(z,z,cc,np.ones((1,3)))
        self.assertLess(m.peak(*a),m.EPS)

    def test_summary(self):
        m.verify(m.read(m.PUBLIC))
