"""Portable conditional worker screens, not an equilibrium certificate."""
from copy import deepcopy
import unittest
import numpy as np
from scripts.lc_evidence import dispatch_common_worker as w


class WorkerTests(unittest.TestCase):
    def test_account(self):
        r = w.physical(.6,.4,1.,.3,.2,1.5,1.)
        self.assertAlmostEqual(r['R'],4.)
        self.assertAlmostEqual(r['mu'],1.)
        self.assertAlmostEqual(r['t'],r['R']/r['final'])
        self.assertAlmostEqual(r['y'],(r['t']/.3)**2*r['R'])

    def test_monotonicity(self):
        self.assertLess(w.boundary(1.,.3,.2,1.5),w.boundary(2.,.3,.2,1.5))
        self.assertLess(w.boundary(1.,.3,.2,1.5),w.boundary(1.,.3,.3,1.5))
        for R in (.4,1.,2.):
            t = w.boundary(R,.3,.2,1.5)
            for side in (.99,1.01):
                s = side*t
                v = R*(1.-s)**2/(1.5*.7**2*s)
                value = (1.-.4*s)*v*v+.04*v
                self.assertGreater((1.-side)*(value-1.),0.)

    def test_dedicated_is_not_immediate(self):
        z = w.screen(.16,.12,.45,.3,.19,1.5,1.)
        x = z['limit']
        self.assertGreater(w.physical(.16,.9*x,.45,.3,.19,1.5,1.)['room'],0.)
        self.assertLess(w.physical(.16,1.1*x,.45,.3,.19,1.5,1.)['room'],0.)
        z2 = w.screen(.15,.12,.45,.3,.19,1.5,1.)
        self.assertGreater(z2['relative'],z['relative'])

    def test_common_scale(self):
        z = [w.screen(.6*u,.4*u,.45,.3,.19,1.5,1.) for u in (.10,.12,.16,.2)]
        self.assertTrue(np.all(np.diff([q['ratio'] for q in z])<0.))

    def test_full_interval(self):
        z = w.screen(.16,.12,.45,.3,.19,1.5,1.)
        level = w.euler(z,.3,.19,1.5,.01,0.)
        rough = w.euler(z,.3,.19,1.5,.01,0.,128)
        self.assertGreaterEqual(rough['upper'],level['upper'])
        for f in np.linspace(.001,1.,101):
            p = w.physical(.16,z['limit']*f,.45,.3,.19,1.5,1.)
            self.assertLessEqual(p['room']/np.sqrt(p['mu']),level['upper']+1.e-10)
        blocked = w.euler(z,.3,.19,1.5,level['upper']+1.,10.)
        self.assertIsNone(blocked['last'])

    def test_frozen(self):
        r = w.read(w.PUBLIC)
        self.assertTrue(w.verify(r))
        for key in ('stock_min','relative_min','continuation_min'):
            c = deepcopy(r)
            c['results']['steel']['allowance']['dual'][key]=0.
            c['seal']=w.prior.prices.SEAL({k:v for k,v in c.items() if k!='seal'})
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                w.verify(c)
