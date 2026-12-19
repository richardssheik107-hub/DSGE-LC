"""Check the common-unit certificates independently of the bisection."""
import unittest

import numpy as np
from scipy.optimize import minimize_scalar

from scripts.lc_evidence import price_history as h
from scripts.lc_evidence.record import read


class HistoryCertificates(unittest.TestCase):
    def test_receipt(self):
        v = h.validate(read(h.OUT))['results']
        self.assertEqual(len(v),180)
        self.assertEqual(sum('poly' in a for a in v),175)
        self.assertLess(max(a['grid_min']-a['rate'] for a in v if 'rate' in a),.00002)
        for a in v:
            if a['slack']:
                c,b,d = a['poly']
                self.assertGreater(c,0)
                self.assertGreater(c+a['top']*(b+d*a['top']),0)
                if b<0<b+2*d*a['top']:
                    self.assertGreater(4*c*d,b*b)

    def test_rebound_with_slack(self):
        # The third quantity is rising but still far below surviving capacity.
        y = np.array([1.,.50,.80,.81,.82,.95])
        cap,high,low,U,L = h.curves(np.ones_like(y),y,0,0.)
        self.assertIn(2,high)
        self.assertNotIn(5,high)
        self.assertAlmostEqual(U[1,0],h.pair.constants(h.pair.PLAN['cases'][0])['upper']
                               -.8+.8*(.8/.97**2)**2)
        self.assertGreater(L[0,2],0)

    def test_multiple_active_pairs(self):
        upper = np.array([[1.,.3,0.],[1.2,-.1,0.]])
        lower = np.array([[1.,0.,.01]])
        d,active = h.optimize(1.,upper,lower)
        self.assertAlmostEqual(d['x'],.5,places=10)
        self.assertEqual(len(set(active)),2)
        self.assertTrue(0<d['weight']<1.)

    def test_independent_search(self):
        gen = np.random.default_rng(243)
        for j in range(len(h.pair.PLAN['cases'])):
            for _ in range(10):
                p,q = np.exp(gen.normal(size=(2,30))*.35)
                end,_,_,upper,lower = h.curves(p,q,j,.005)
                if not len(upper):
                    continue
                ans,_ = h.optimize(end,upper,lower)
                def obj(x):
                    v = np.array([1.,x,x*x])
                    return max(lower@v)/min(upper@v)
                est = minimize_scalar(obj,bounds=(0,end),method='bounded',
                                      options={'xatol':1e-13})
                self.assertTrue(est.success)
                best = min(obj(0),obj(end),est.fun)
                self.assertAlmostEqual(best,ans['rate'],delta=1e-7)


if __name__=='__main__':
    unittest.main()
