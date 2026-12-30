import unittest

import numpy as np

from scripts.lc_evidence import dispatch_support_buyer as x


class Buyer(unittest.TestCase):
    def test_inverse_both_regimes(self):
        for volume in (.08,.10,.16):
            for price in (.02,.4,1.,5.):
                t = x.invert(price,volume,.3,2.,.1)
                self.assertAlmostEqual(x.price_of(t,volume,.3,2.,.1),price)

    def test_original_and_price_conflict(self):
        # q,s,s0,x,f,i0,w0,w1,reserve,batch,f0
        v = [1.,.299,.30,.4,.599,.10,.04,.04,.10,.34,.5]
        v[9] = v[3]+v[7]+v[8]-x.A*(v[2]-v[5])
        v[1] = v[0]+x.A*v[2]-v[3]-v[4]
        bounds = np.array([1.,v[1]/v[2]])
        pi = 1.+.4*(v[4]-.45)
        def calc(p):
            return x.strong(v,bounds,bounds,p,p,1.,pi,dict(k=.4,star=.45))
        self.assertAlmostEqual(calc(1.)[0],1.)
        self.assertIsNone(calc(.5))

    def test_common_entering_quote(self):
        v = np.zeros((8,25))
        v[:,23:25] = 1.
        y = np.zeros(6)
        y[4] = .04
        for m in ('spot','close'):
            l,h = x.prices(v,y,m)
            self.assertEqual(bool(np.all(l<=h)),m=='spot')

    def test_log_demand(self):
        p = dict(k=.4,star=.45)
        f0,X0,P0 = .8,.45,1.
        pi = P0+p['k']*(f0-p['star'])
        for u in (.5,.75,1.2):
            P = x.price_of(u,f0,pi,p['k'],p['star'])
            self.assertAlmostEqual(x.rhs(P,u*f0,X0*u**(-1.5),p),x.rhs(P0,f0,X0,p))

    def test_seal(self):
        x.verify(x.read(x.PUBLIC))
