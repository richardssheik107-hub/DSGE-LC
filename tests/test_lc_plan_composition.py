"""Public and synthetic tests of timing, paired months and route accounting."""
import itertools
import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import plan_composition as pc
from scripts.lc_evidence.record import read


def linear_program(x,t,levels,f,r):
    # Independent variables for full months and two subperiods. No differenced
    # weights and no closed-form capacity argument from the tested implementation.
    rows,months = len(t),len(levels)
    n = 2*months+4*rows+1
    eye = np.eye(n)
    current = eye[:2*months].reshape(months,2,n)
    pre,post = eye[2*months:-1].reshape(2,rows,2,n)
    a = f[:,None,None]*pre+(1-f[:,None,None])*post-current[t+1]
    cov = (x-x.mean())@((post[:,1]-post[:,0])-(current[t,1]-current[t,0]))
    c = (pre-post).reshape(-1,n)
    le = np.vstack([cov,c-eye[-1],-c-eye[-1]])
    bounds = [(v-r,v+r) for v in levels[:,:2].ravel()]+[(0,100)]*(4*rows)+[(0,None)]
    z = linprog(eye[-1],A_ub=le,b_ub=np.zeros(len(le)),A_eq=a.reshape(-1,n),b_eq=np.zeros(2*rows),
                bounds=bounds,method='highs')
    if not z.success:
        raise AssertionError(z.message)
    return z.fun


class PlanCompositionTests(unittest.TestCase):
    def test_analytic_criterion_against_monthly_program(self):
        # Consecutive and gapped dates. The first observation is known before
        # production starts so the pre-start slice has no mass.
        t = np.array([0,1,2,4,5,8,9])
        f = np.array([0.,.40,.35,.30,.32,.34,.41])
        levels = np.column_stack((np.full(11,47.),np.array([50,51,48,50,52,51,49,48,49,50,49])))
        x = np.diff(levels[:,1])[t]
        for step in (0.,.5,1.5):
            for sign in (-1,1):
                proof = []
                a = pc.timing(sign*x,t,levels,f,step,proof)
                self.assertAlmostEqual(a['min_spread'],linear_program(sign*x,t,levels,f,step),places=8)
                self.assertLessEqual(a['post'],1e-9)
                self.assertEqual(len(proof),len(t)*2)
                for row in proof:
                    s = row['pre_fraction']
                    self.assertAlmostEqual((row['pre'] or 0)*s+row['post']*(1-s),row['current'])

    def test_rounding_shares_months_across_adjacent_changes(self):
        x = np.array([1.,4.,-.5,7.])
        t = np.array([0,1,2,3])
        q = np.arange(10).reshape(5,2)+20.
        u,w = pc.shared_loadings(x,t,len(q))
        cases = []
        for v in itertools.product([-.5,.5],repeat=q.size):
            z = q+np.reshape(v,q.shape)
            cases.append(float(u@np.diff(np.log(z[:,1]/z[:,0]))))
        np.testing.assert_allclose(pc.rounding_interval(w,q,.5),[min(cases),max(cases)],atol=1e-11)
        with self.assertRaises(ValueError):
            pc.shared_loadings(x,np.array([0,1,1,3]),len(q))

    def test_subperiods_and_available_dates(self):
        d = dict(issue='2024-02-12 09:20',month='2024-02',early_end='2024-02-01',
                 quote_end='2024-02-08',prior_issue='2024-01-11 12:00')
        self.assertEqual(pc.observed_at(d,'earlier'),'2024-01-11')
        self.assertEqual(pc.observed_at(d,'spot'),'2024-02-08')
        self.assertEqual(pc.observed_at(d,'miss'),'2024-02-12')
        self.assertEqual(pc.issue_fraction(d,True),12/29)
        self.assertEqual(pc.issue_fraction(d,False),11/29)
        self.assertEqual(pc.issue_fraction(dict(d,issue='2024-01-31'),True),0.)
        with self.assertRaises(ValueError):
            pc.quantities(dict(d,quote_end=d['issue'][:10]))

    def test_midpoint_sign_and_vintage_bridge(self):
        x = np.array([[30.,20.,40.,10.]]*5)
        y = x+np.array([[1.,-1.,0.,0.],[-4.,2.,3.,-1.],[3.,1.,0.,1.],
                        [-4.,-2.,3.,1.],[0.,1.,0.,0.]])
        initial = np.array([0.,3.,0.,-2.,8.])
        a = np.array([1.,-2.,1.,3.,4.])
        b = np.array([1.,2.,3.,1.,-2.])
        z = pc.allocate(x,y,initial,a,b)
        total = y.sum(1)-100.
        for key,loss in [('mae',np.abs),('mse',np.square)]:
            self.assertTrue(np.allclose(z[key][:,2:-1].sum(1),loss(total-a)-loss(total-b)))
            self.assertTrue(np.allclose(z[key][:,2:].sum(1),loss(initial-a)-loss(initial-b)))
            self.assertTrue(np.allclose(z[key][0],0.))

    def test_records(self):
        v = pc.validate(read(pc.OUT))
        z = v['editions']['miss']
        self.assertEqual((z['n'],z['before_month']),(21,1))
        self.assertEqual(v['editions']['earlier']['before_month'],v['editions']['earlier']['n'])
        self.assertGreater(z['low'][0][0],0.)
        self.assertLess(z['low'][1][0],0.)
        self.assertGreater(z['high'][1][0],0.)
        self.assertGreater(z['intervals']['util'][0],0.)
        self.assertLess(z['clock']['through0.5']['min_spread'],z['clock']['through0.0']['min_spread'])
        self.assertGreater(z['clock']['before0.5']['min_spread'],z['clock']['through0.5']['min_spread'])
        v['replay']['published']['mae']['average'][2] += .1
        with self.assertRaises(ValueError):
            pc.validate(v)
