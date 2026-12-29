from fractions import Fraction
from itertools import combinations
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_v2_signal as s


class V2Signal(unittest.TestCase):
    def setUp(self):
        self.q = np.array([[1.,2.,2.,2.,2.,2.,2.,2.]])
        self.w = np.full((1,8),.125)

    def test_same_observed_denominator(self):
        # Both marginal ratios match someplace in the base box, but never
        # at the same base. Even perfect foresight or any convex mix fails.
        q = np.ones_like(self.q)
        masks = s.test_cells(q,self.w,100.,100.,110.,110.,100.,110.)
        self.assertTrue(masks['output'].all())
        for k in ('unconditional','subsets','convex','full'):
            self.assertFalse(masks[k].any())

    def test_realization_must_be_in_its_information_cell(self):
        # All non-singleton cells containing the only compatible realization
        # have strictly positive mass on q=1. A cell of only q=2 is ineligible.
        r = s.test_cells(self.q,self.w,200.,200.,100.,100.,100.,100.)
        expected = [True]+[False]*7
        np.testing.assert_array_equal(r['output'][0],expected)
        np.testing.assert_array_equal(r['convex'][0],expected)
        self.assertFalse(r['subsets'].any())
        self.assertFalse(r['unconditional'].any())
        self.assertFalse(r['full'].any())

    def test_unconditional_and_full_are_incomparable(self):
        def mask(plan):
            return {k:v[0,0] for k,v in s.test_cells(
                self.q,self.w,plan,plan,100.,100.,100.,100.).items()}
        self.assertEqual(mask(187.5),dict(unconditional=True, subsets=True, convex=True,
                                        output=True, full=False))
        self.assertEqual(mask(100.),dict(unconditional=False, subsets=True, convex=True,
                                       output=True, full=True))
        self.assertEqual(mask(150.),dict(unconditional=False, subsets=True, convex=True,
                                       output=True, full=False))

    def test_each_cell_uses_its_sdf_mass(self):
        w = np.array([[2.]+[3.]*7])/23.
        r = s.test_cells(self.q,w,160.,160.,100.,100.,100.,100.)
        self.assertTrue(r['subsets'][0,0])
        self.assertFalse(r['unconditional'][0,0])
        physical = s.test_cells(self.q,self.w,160.,160.,100.,100.,100.,100.)
        self.assertFalse(physical['subsets'][0,0])

    def test_tolerance_applies_to_growth_levels(self):
        q = np.ones_like(self.q)
        for base in (100.,1.e6):
            for step,hit in ((.5,True),(2.,False)):
                high = base*(1.+step*s.EPS)
                with self.subTest(base=base,step=step):
                    r = s.test_cells(q,self.w,high,high,base,base,base,base)
                    self.assertEqual(r['subsets'].all(),hit)
                    self.assertTrue(r['output'].all())
                    r = s.test_cells(q,self.w,base,base,high,high,base,base)
                    self.assertEqual(r['output'].all(),hit)

    def test_reject_invalid_boundary_or_layout(self):
        with self.assertRaises(ValueError):
            s.test_cells(self.q,self.w,200.,100.,100.,100.,100.,100.)
        with self.assertRaises(ValueError):
            s.test_cells(self.q,self.w,100.,200.,100.,100.,0.,100.)
        with self.assertRaises(ValueError):
            s.test_cells(self.q,self.w*8.,100.,200.,100.,100.,90.,100.)
        with self.assertRaises(ValueError):
            s.test_cells(self.q[:,:-1],self.w[:,:-1],100.,200.,100.,100.,90.,100.)

    def test_enumeration_matches_rational_pairwise_reference(self):
        q = np.array([np.arange(5,13)/8.,np.array([9,17,19,8,11,16,20,21])/16.])
        w = np.array([[1,2,3,4,5,6,7,4],[2,3,2,6,5,6,4,4]])/32.
        args = (93.,94.,102.,104.,91.,105.)
        data = s.test_cells(q,w,*args)
        f = Fraction.from_float
        hlo,hhi,ylo,yhi,blo,bhi = map(f,args)
        tol = f(s.EPS)
        for i in range(len(q)):
            qq,ww = tuple(map(f,q[i])),tuple(map(f,w[i]))
            for j,value in enumerate(qq):
                picks = [k for k in range(8) if k!=j]
                low,high = max(blo,ylo/(value+tol)),min(bhi,yhi/(value-tol))
                feasible = []
                for r in range(8):
                    for cell in combinations(picks,r):
                        ids = (j,*cell)
                        h = sum(ww[k]*qq[k] for k in ids)/sum(ww[k] for k in ids)
                        feasible.append(max(low,hlo/(h+tol))<=min(high,hhi/(h-tol)))
                result = dict(unconditional=feasible[-1],subsets=any(feasible),
                              convex=max(low,hlo/(max(qq)+tol))<=min(high,hhi/(min(qq)-tol)),
                              output=low<=high,full=feasible[0])
                self.assertEqual({k:v[i,j] for k,v in data.items()},result)


class ExtractDatedPlan(unittest.TestCase):
    def test_layer_two_parent_link_and_producer_sdf(self):
        class Stub:
            prob = np.full(8,.125)
            m = SimpleNamespace(p=SimpleNamespace(beta=.97,gamma=(1.,2.)),qref=10.)

            def allocation(self,x,v):
                return v

            def equations(self,x,p,f,scaled):
                d = self.m.p.beta*(p['consumption'][:,None,1]
                                   /f['consumption'][:,1].reshape(8,8))**2.
                e = np.zeros((8,20))
                e[:,18] = (d*(p['planned'][:,None]-f['q'].reshape(8,8))).mean(1)
                return e/self.m.qref if scaled else e

        q0 = np.arange(10.,18.)
        later = 10.+np.arange(64)/5.
        consumption = .5+np.arange(64)/32.
        w = consumption.reshape(8,8)**-2.
        w /= w.sum(axis=1,keepdims=True)
        plan = (w*later.reshape(8,8)).sum(axis=1)
        parent = dict(q=q0,planned=plan,consumption=np.ones((8,2)))
        child = dict(q=later,consumption=np.column_stack((np.ones(64),consumption)))
        state = np.zeros((64,27))
        state[:,4],state[:,17] = np.repeat(q0,8),np.repeat(plan,8)
        Q,W = s.extract(Stub(),[None,np.zeros((8,27)),state],[None,parent,child],2)
        np.testing.assert_allclose(Q,later.reshape(8,8)/q0[:,None],rtol=0.,atol=1.e-14)
        np.testing.assert_allclose(W,w,rtol=0.,atol=1.e-14)
        state[0,17] += .01
        with self.assertRaises(AssertionError):
            s.extract(Stub(),[None,np.zeros((8,27)),state],[None,parent,child],2)


if __name__=='__main__':
    unittest.main()

