"""Independent bounds on how much of the plant report would have to be post-dispatch."""
from itertools import product
import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import feed_clock as clock
from scripts.lc_evidence.record import read

fc = clock.fc


class CommonComponent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = fc.validate(read(fc.OUT))
        cls.w = clock.validate(read(clock.OUT))
        cls.cases = cls.f['results']

    def test_calendar_and_volumes(self):
        self.assertEqual(self.w['coinciding'],3)
        for clock_name,row in self.w['results'].items():
            for j,c in enumerate(fc.PLAN['terms']):
                self.assertAlmostEqual(row['qs']+c*row['ps'],row['stats'][j])
            self.assertEqual(row['bounds']['0.0']['excluded'],clock_name=='last')
            self.assertEqual(row['bounds']['0.01']['excluded'],clock_name=='last')
            self.assertFalse(row['bounds']['0.05']['excluded'])
        self.assertEqual(self.w['results']['nearest']['later'],5)
        for source in self.f['goal'][0]:
            self.assertLess(source,0.)
        self.assertGreater(self.f['goal'][1][0],0.)
        self.assertLess(self.f['goal'][1][1],0.)

    def test_mass_program(self):
        # Independently maximize the weekly second projection with two separate free slots,
        # allowing arbitrary mixtures and not requiring a common risk mix across buckets.
        for width,u in self.cases.items():
            upper = {k:-q['value'] for k,q in u['high'].items()}
            lower = {k:q['value'] for k,q in u['low'].items()}
            t = u['screen']
            self.assertAlmostEqual(t['lower'],min(0.,min(lower.values())))
            for name,size in self.f['sizes']['common_last'].items():
                free = np.array([k.startswith('free') for k in upper]).astype(float)
                A = np.stack([free,np.ones_like(free)])
                b = [u['room']/size,1.]
                result = linprog(-np.array(list(upper.values())),A_ub=A,b_ub=b,method='highs-ipm')
                self.assertTrue(result.success)
                self.assertAlmostEqual(-result.fun,t['comparisons'][name]['upper'])
                self.assertEqual(t['comparisons'][name]['excluded'],
                                 width=='0.0' or (width=='0.01' and name!='minimum'))

    def test_no_single_ray(self):
        for width in ['0.0','0.01']:
            t = self.cases[width]['screen']
            self.assertTrue(t['first'])
            for prefix in ['mean','median','pooled']:
                # Two negative residuals in coordinate A enforce same sign, opposite signs in B.
                self.assertGreater(t['comparisons'][prefix]['weekly_gap'],0.)
                self.assertLess(t['monthly_gap'],0.)
                for x,y,a,b in product([-1,1],repeat=4):
                    self.assertFalse(x*a<0 and y*a<0 and x*b>0 and y*b<0)

    def test_remaining_tonnes(self):
        # Even dropping the joint addition constraint, enough mass must still be admitted.
        for d,expected in [('0.0',[.6137,.4907,.5637,.5677,.4615]),('0.01',[.5921,.4714,.5429,.5469,.4427])]:
            u = self.cases[d]
            model = fc.fr.fa.Access(*fc.fr.CASES[u['key']])
            b = model.anchor
            locked = float((b['client'][0]+b['earmarked'][0])/b['q'][0])
            self.assertAlmostEqual(locked,.10026123161,places=9)
            i,l,other = [max(-r['value'] for k,r in u['high'].items() if k.startswith(p))
                         for p in ('free','locked',('client','seller'))]
            for row,n in zip(self.w['results'].values(),expected,strict=True):
                take = (row['level']*row['stats'][1]-u['room']*i-locked*l)/other
                self.assertAlmostEqual(take,n,delta=5.1e-5)
                self.assertGreater(take/row['level'],.61)

    def test_coinciding_label(self):
        a,b,l,h = [np.array(x) for x in [[0,2,2],[0,2,1],[5.,10.,5.],[5.,20.,8.]]]
        z = {k:u for k,u,_ in clock.alternatives(a,b,l,h)}
        self.assertTrue(all(u[0]==5. or abs(u[0]-5.)<1.e-12 for u in z.values()))
        np.testing.assert_array_equal(z['nearest'],[5,10,8])
        np.testing.assert_allclose(z['linear'],[5,15,7])


if __name__=='__main__':
    unittest.main()
