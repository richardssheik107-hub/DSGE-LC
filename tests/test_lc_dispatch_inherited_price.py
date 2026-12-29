"""Small analytical tests for the fixed-successor certificates."""
from itertools import permutations
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_inherited_price as a


class InheritedPrice(unittest.TestCase):
    def test_current_consumption_cancels(self):
        rng = np.random.default_rng(782)
        P,Q = rng.uniform(.1,1.,(2,8))
        C = rng.uniform(.01,2.,(8,3))
        gamma = np.array([.8,2.,4.])
        r = a.moments(P,Q,C,gamma,.99)
        wide = a.moments(np.repeat(P,2),np.repeat(Q,2),np.repeat(C,2,axis=0),gamma,.99)
        for k in r:
            a.close(r[k],wide[k])
        for parent in ([.3,1.,2.],[.0001,5.,1.e3]):
            M = .99*(np.asarray(parent)/C)**gamma
            a.close(r['values'],np.average(np.tile(P[:,None],(1,3)),axis=0,weights=M))
            a.close(r['forecast'],np.average(Q,weights=M[:,0]))

    def test_unique_price_and_all_rankings(self):
        for vals in permutations([.81,.94,1.01]):
            V = np.array([vals])
            h = .15*np.sign(V-.94)
            for F in (.92,.94,.96):
                p = a.quota.projected(h,np.array([F]),V,.15,.25)[0]
                a.close(p,[.94-F,0.,0.])
                b = a.quote_bound(vals,F,.15,.25,.7,.2)
                self.assertEqual(b['median'],.94)
                self.assertEqual(b['lower']>0.,F!=.94)

    def test_ties_can_change_allocation_not_quote(self):
        V = np.array([[1.,1.,1.2]])
        for h in ([-.2,0.,.2],[0.,-.2,.2],[-.08,-.12,.2]):
            a.close(a.quota.projected(np.array([h]),np.array([1.]),V,.2,.05)[0],[0.]*3)
        self.assertGreater(a.quote_bound(V[0],1.01,.2,.05,1.,1.)['lower'],0.)

    def test_robust_projection_bound(self):
        limit,unit,spot,qty = .2,.1,.53,.25
        # Prescribe inputs by reversing an exact projection with two tied free owners.
        e = a.TOL*qty*.9
        h = np.array([[-.1+e,.2-e,-.1]])
        F = 1.
        V = F+np.array([[-unit*e,.03,0.]])+a.TOL*spot*.9
        p = a.quota.projected(h,np.array([F]),V,limit,unit)[0]
        self.assertLess(abs(p[0]),a.TOL*spot)
        self.assertLess(max(abs(p[1:])),a.TOL*qty)
        result = a.quote_bound(V[0],F,limit,unit,spot,qty)
        self.assertEqual(result['lower'],0.)
        self.assertAlmostEqual(result['radius'],a.TOL*(spot+2.*unit*qty)
                               +unit*a.TAU['bond_clear']+a.TAU['inherited'],places=16)

    def test_budget_floor_is_conditional_on_financier_position(self):
        for q in (.87,1.5):
            c,face,gamma=.002,.2,2.
            b = a.plan_bound(.2,.201,.3,0.,c+q*face,face,gamma,q/c**gamma)
            self.assertLessEqual(b['bond_floor'],q)
            self.assertGreater(b['mass_floor'],0.)
            self.assertGreater(b['lower'],.00099)
        with self.assertRaises(ValueError):
            a.plan_bound(.2,.201,.3,1.e-14,.2,.2,2.,1.e6)
        with self.assertRaises(ValueError):
            a.plan_bound(.2,.201,.3,0.,.2,.2,2.,1.)

    def test_no_borrowed_or_incomplete_market(self):
        for values in ([1.,2.],[1.,1.,1.,1.],[1.,np.nan,1.]):
            with self.assertRaises(ValueError):
                a.quote_bound(values,1.,.2,1.,1.,1.)
        with self.assertRaises(ValueError):
            a.quote_bound([.9,1.,1.1],1.,0.,1.,1.,1.)
        C = np.ones((8,3))
        C[-1,1] = 0.
        with self.assertRaises(ValueError):
            a.moments(np.ones(8),np.ones(8),C,np.ones(3),.99)


if __name__=='__main__':
    unittest.main()
