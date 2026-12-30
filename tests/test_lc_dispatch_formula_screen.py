import unittest

import numpy as np

from scripts.lc_evidence import dispatch_formula_screen as s


class TestRecipeScreen(unittest.TestCase):
    def setUp(self):
        self.f = np.array([.41,.91,1.7])
        self.L = np.array([.22,.44,.41])
        self.pi = np.array([1.4,.9,1.1])
        self.w = np.array([1.6,2.,.7])
        self.par = (.7,.5,.8,1.,.3,.5)

    def run_at(self,b,c):
        return s.f.m.technology(self.f,self.L,self.pi,self.w,self.par,b,c,s.SHARE)

    def test_revert(self):
        n,y,r,mu = self.run_at(0.,0.)
        np.testing.assert_allclose(r,self.pi*self.f/.15)
        np.testing.assert_allclose(n,.6*r/self.w)
        np.testing.assert_allclose(y,(n/.8)**.6*(self.f/.7)**.15*(self.L/.5)**.1)
        np.testing.assert_allclose(mu,.1*r/self.L)

    def test_end(self):
        n,y,r,mu = self.run_at(1.,1.)
        np.testing.assert_allclose(y/.5,(self.f+self.L)/1.2)
        np.testing.assert_allclose(y/.5,(n/.3)**.8)
        np.testing.assert_allclose(r,self.pi*(self.f+self.L)+self.w*n/.8)
        np.testing.assert_allclose(mu,self.pi)

    def test_interior(self):
        for b in (.125,.25,.5,.875):
            n,y,r,mu = self.run_at(b,b)
            a = .25+b*(s.SHARE-.25)
            m = ((self.f/.7)**.6*(self.L/.5)**.4)**(1.-b)*((self.f+self.L)/1.2)**b
            labor = (n/(.8**(1.-b)*.3**b))**.8
            p = -b/(1.-b)
            total = a*m**p+(1.-a)*labor**p
            np.testing.assert_allclose(y,.5**b*total**(1./p))
            v = r*a*m**p/total
            np.testing.assert_allclose(self.pi,v*((1.-b)*.6/self.f+b/(self.f+self.L)))
            np.testing.assert_allclose(mu,v*((1.-b)*.4/self.L+b/(self.f+self.L)))
            np.testing.assert_allclose(self.w*n,.8*(r-v))

    def test_gradient(self):
        a = 1.e-20j
        z,b,c = [np.array(self.run_at(*q)).imag/a.imag for q in ((a,a),(a,0.),(0.,a))]
        np.testing.assert_allclose(z,b+c,atol=1.e-12)
        y = s.f.local.forward(*(np.array(self.run_at(k*.0002,k*.0002)) for k in range(5)),.0002)
        np.testing.assert_allclose(z,y,atol=1.e-9)

    def test_scope(self):
        v = dict(full=dict(peak=[1.]*23,gross_miss=.2,gross_slope=-.4))
        self.assertTrue(s.eligible(dict(peak=1.e-9),dict(b=v)))
        self.assertFalse(s.eligible(dict(peak=1.1e-8),dict(b=v)))
        v['full']['gross_slope']=0.
        self.assertFalse(s.eligible(dict(peak=1.e-9),dict(b=v)))

    def test_public(self):
        s.verify(s.read(s.PUBLIC))
