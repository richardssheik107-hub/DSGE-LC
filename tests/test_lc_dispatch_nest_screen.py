"""#946. Primal, net margins, zero limit, screening and signed output."""
from unittest import TestCase
import numpy as np

from scripts.lc_evidence import dispatch_nest_screen as s

m = s.f.m


class Nested(TestCase):
    base = (.61,.39,1.2,2.)
    share = .58

    def test_split_at_reference(self):
        f,L,N,Y = self.base
        R = N/.60
        z = m.stages(f,L,.25*R,1.,self.base,self.share,1.,1.)
        np.testing.assert_allclose(z[:4],[N,Y,R,.25*R],rtol=1.e-13)
        self.assertAlmostEqual(z[4]+z[5],N)
        self.assertAlmostEqual(.25*R/(z[4]+.25*R),self.share)

    def test_old_formula_limit(self):
        f,L,w,pi = .68,.34,1.14,.87
        z = m.stages(f,L,pi,w,self.base,self.share,0.,0.)
        R = f*pi/.15
        N = .60*R/w
        Y = 2.*(f/.61)**.15*(L/.39)**.1*(N/1.2)**.6
        np.testing.assert_allclose(z[:5],[N,Y,R,.1*R/L,0.],rtol=1.e-13)

    def test_two_margins_net_of_labor(self):
        a,n,ell = m.coefficients(self.base,self.share,.7)
        f,L,w,pi = .57,.34,1.1,.45
        N,y,R,mu,*_ = m.stages(f,L,pi,w,self.base,self.share,.7,.7)
        def revenue(f,L,N):
            x = ((f/.61)**.6*(L/.39)**.4)**.3*(f+L)**.7
            return R/y*2.*x**a*((N-ell*x)/(1.2*n/.6))**n
        self.assertAlmostEqual(revenue(f,L,N),R)
        inputs = np.array([f,L,N])
        grad = [np.imag(revenue(*(inputs+1j*1.e-20*r)))/1.e-20 for r in np.eye(3)]
        np.testing.assert_allclose(grad,[pi,mu,w],atol=1.e-13)

    def test_equal_material_counterfactual(self):
        x = m.stages(.8,.3,.49,1.,self.base,self.share,1.,1.)
        y = m.stages(.3,.8,.49,1.,self.base,self.share,1.,1.)
        np.testing.assert_allclose(x,y,atol=1.e-14)
        self.assertAlmostEqual(x[3],.49)
        self.assertAlmostEqual(x[0]+.49*1.1,x[2]*.85)

    def test_gate_is_conjunctive(self):
        r = {'processing':{'peak':[.01]*10},'joint':{}}
        slopes = -np.ones((2,12))
        for key in s.marks.MARKS:
            r['joint'][key] = dict(slopes=slopes,untouched=.1,bounds={'stock_strip':{'optimistic':.087}})
        self.assertTrue(s.eligible({'linear':0.},dict(first=r)))
        r['joint'][next(iter(s.marks.MARKS))]['untouched'] = .096
        self.assertFalse(s.eligible({'linear':0.},dict(first=r)))

    def test_certificate(self):
        s.verify(s.read(s.PUBLIC))
