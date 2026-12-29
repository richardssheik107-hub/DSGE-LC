import unittest

import numpy as np

from scripts.lc_evidence import dispatch_commit_ces as c


class Worker(unittest.TestCase):
    def setUp(self):
        n,s,a,alpha,h,w = .6,.2,.03,.1,1.4,.2
        P,L,k,star = 1.2,.4,.2,.1
        f = np.linspace(.05,.6,72)
        R = (P+k*np.maximum(f-star,0.))*f/s
        C = np.log(w)/h+np.log(a)+n*np.log(n)+alpha*np.log(L)
        self.p = dict(n=n,h=h,s=s,al=4.,k=k,star=star,t0=np.log(.8)/h,
                      resource=C,P=P,per=.04,base=.1,flex=f,pressure=np.zeros((3,72)),
                      Q=np.ones(72),lo=np.full(72,.8),hi=np.full(72,1.5))
        self.omega,self.L,self.a,self.R = w,L,a,R

    def test_unit(self):
        k = np.array([2.,3.,5.])
        lo = c.unit_floor(.5,2.,.5,k)
        self.assertGreater(lo,0.)
        for slope in k:
            x = np.geomspace(1.e-3,10.,1000)
            cost = .25/3.+.5*(x-.5)+.5*slope*(x-.5)**2
            self.assertTrue((cost>=lo*x).all())
        with self.assertRaises(ValueError):
            c.unit_floor(.5,2.,.5,np.array([1.]))

    def test_ces(self):
        p = self.p
        f = p['flex']
        Y,w,N = c.totals(p,f)
        self.assertTrue((np.diff(Y)>0.).all() and (np.diff(w)<0.).all())
        yb = self.a*(p['n']*self.R/w)**p['n']*f**p['s']*self.L**.1
        price = self.R/yb
        np.testing.assert_allclose(.8*w**(-p['h'])+self.omega*price**(-p['h']),1.,atol=1.e-12)
        np.testing.assert_allclose(Y*self.omega*price**(-1.-p['h']),yb,rtol=1.e-12)
        np.testing.assert_allclose(N,.8*w**(-1.-p['h'])*Y+p['n']*self.R/w,rtol=1.e-12)

    def test_stationary(self):
        p = self.p
        U = c.net(p,p['flex'],p['lo'],p['hi'])
        for x in np.linspace(.8,1.5,10):
            self.assertLessEqual(np.max(c.net(p,p['flex'],x,x)-U),1.e-12)
        self.assertGreater(np.min(np.diff(U)),0.)

    def test_bounds(self):
        p = dict(self.p,flex=np.full(72,.5),resource=-.2)
        p['pressure'][1] = .01
        p['pressure'][2] = .05
        lo,hi = c.intervals(p)
        self.assertLess(np.max(hi-lo),1.e-12)
        self.assertTrue((lo[0]<=lo[1]).all())
        self.assertTrue((np.diff(lo,axis=1)>0.).all())

    def test_fixed(self):
        f = np.arange(432).reshape(2,3,72)
        out = c.select(f,3)
        np.testing.assert_array_equal(out[:,:8],f[0,:,:8])
        np.testing.assert_array_equal(out[:,8:32],f[1,:,8:32])
        np.testing.assert_array_equal(out[:,32:40],f[0,:,32:40])
        np.testing.assert_array_equal(out[:,40:],f[1,:,40:])
