import unittest

import numpy as np

from scripts.lc_evidence import dispatch_support_expenses as x


def params():
    return dict(K=.61,old=.3,mu=.08,r=.75,b=8.,chi=6.,c=.7,eta=4.,adj=.15,k=2.5,xi=2.55,
                rho=.2,u=.875,ded=.25,m=.2,q0=.21,plan=.2,toll=.045)


class ExpenseTests(unittest.TestCase):
    def test_tangent(self):
        z = params()
        for tol in (.025,.045,.08):
            v = dict(z,toll=tol)
            first,lower,error,point = x.certificate(v,[1.2,1.4,.93],.14,.29)
            self.assertGreaterEqual(lower+x.E,first)
            self.assertLess(error,x.E)
            self.assertGreaterEqual(point[1],max(point[0],tol/v['ded'])/v['u'])
            for q in np.linspace(.14,.29,41):
                for a in np.linspace(max(q,tol/z['ded'])/z['u'],.65,41):
                    trial = 1.4/(.93+q/5.)+.2*q-1.2+x.plant(q,a,v)[0]
                    self.assertGreaterEqual(trial+x.E,lower)

    def test_common_curvature(self):
        z = params()
        r,b,mu = z['r'],z['b'],z['mu']
        def bill(q,a):
            units = q/a-r
            return mu*a*(r/(1.+b)+units+.5*b/r*units**2)
        a = np.array([.12,.05,.024,.061,.015,.014])
        q = a*np.array([.82,.73,.79,.75,.57,.6])
        self.assertGreater(bill(q,a).sum(),bill(q.sum(),a.sum()))
        self.assertAlmostEqual(bill(.77*a,a).sum(),bill(.77*a.sum(),a.sum()),places=13)

    def test_buyer(self):
        par = dict(a0=1.5,k=.8,star=.1,H=1.,phi=.15,ab=1.8)
        y,w,labor = x.buyer(.11,.115,.1,1.3,.35,par)
        self.assertGreater(min(y,w,labor),0.)
        for q in (.10,.20,.40):
            expected = x.use.remaining(.115,1.308,.1,q,.35,par)
            self.assertAlmostEqual(y-w/(labor+q/5.),expected,places=11)

    def test_public(self):
        self.assertEqual(len(x.verify(x.read(x.PUBLIC))),2)
