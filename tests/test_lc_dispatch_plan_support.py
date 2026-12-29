"""Synthetic checks for #755, including a separate small linear program."""
import unittest

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
import warnings

from scripts.lc_evidence import dispatch_plan_support as p


def box(lo=.8,hi=1.2):
    return np.full((1,8),.125),np.full((1,8),lo),np.full((1,4,8),hi)


class SupportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # HiGHS has one process-wide worker pool, even across test modules.
        try:
            from scipy.optimize._highspy._core import _Highs
        except ImportError:
            return
        reset=getattr(_Highs,'resetGlobalScheduler',None)
        if reset is not None:
            reset(True)
            cls.addClassCleanup(reset,True)

    def test_common_prior_cannot_take_both_endpoints(self):
        for fixed in (90.,110.):
            q,both = p.support(*box(1.,1.),[[100.,fixed,fixed,10.,0.,0.]])
            self.assertTrue(q.all() and both.all())
        q,both = p.support(*box(1.,1.),[[100.,90.,110.,10.,0.,0.]])
        self.assertTrue(q.all())
        self.assertFalse(both.any())

    def test_realized_branch_also_contributes_to_plan(self):
        q,both = p.support(*box(),[[100.,80.,120.,0.,0.,0.]])
        self.assertTrue(q.all())
        self.assertFalse(both.any())
        _,both = p.support(*box(),[[100.,85.,120.,0.,0.,0.]])
        self.assertTrue(both.all())

    def test_producer_weights_change_the_joint_plan_only(self):
        w,lo,hi = box()
        w[:,:4],w[:,4:] = .2,.05
        q,both = p.support(w,lo,hi,[[100.,85.,120.,0.,0.,0.]])
        self.assertTrue(q.all() and both[:,:,4:].all())
        self.assertFalse(both[:,:,:4].any())

    def test_relaxations_do_not_release_floor(self):
        q,both = p.support(*box(),[[100.,100.,75.,0.,0.,0.]])
        self.assertFalse(q.any() or both.any())

    def test_installed_slots_and_ore_are_distinct(self):
        unit = np.ones((1,3))
        raw = dict(q=unit,own=.9*unit,toll=.1*unit,free_floor=np.array([.3]),batch=np.array([2.6]),
                   floor=np.array([[.25,.5]]),room=np.array([[.5,.2,.1]]))
        lo,hi = p.physical(raw,.3*unit)
        p.close(lo,[2.7])
        p.close(hi,[[3.55,4.15,3.8,4.7]])
        p.close(raw['room'],[[.5,.2,.1]])

    def test_invalid_sibling_boxes(self):
        w,lo,hi = box()
        obs = [[100.,100.,100.,1.,1.,1.]]
        for u,l,h in [(w*2,lo,hi),(w,-lo,hi),(w,lo,hi*.5)]:
            with self.assertRaises((ValueError,AssertionError)):
                p.support(u,l,h,obs)

    def test_projection_against_direct_sibling_program(self):
        rng = np.random.default_rng(755)
        n = 4
        w = rng.dirichlet(np.ones(8),size=n)
        lo = rng.uniform(.75,.95,size=(n,8))
        hi = rng.uniform(1.,1.2,size=(n,4,8))
        obs = np.array([[100,104,115,2,1,1],[100,92,84,5,1,1],
                        [100,114,91,2,3,1],[100,80,103,3,1,1]],float)
        _,joint = p.support(w,lo,hi,obs)
        # Variables are all eight realized quantities and the single
        # predecessor. Do not eliminate the unobserved siblings here.
        for i,(prior,h,q,dp,dh,dq) in enumerate(obs):
            for k in range(4):
                mat = np.vstack([np.column_stack((np.eye(8),-hi[i,k])),
                                 np.column_stack((-np.eye(8),lo[i])),
                                 np.r_[w[i],0],np.r_[-w[i],0]])
                rhs = np.r_[np.zeros(16),h+dh,-h+dh]
                s = (2*i+k)%8
                bounds = [(0,None)]*8+[(prior-dp,prior+dp)]
                bounds[s] = (q-dq,q+dq)
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads.*',
                                            category=OptimizeWarning)
                    fit = linprog(np.zeros(9),A_ub=mat,b_ub=rhs,bounds=bounds,method='highs-ds',
                                  options=dict(threads=1))
                self.assertIn(fit.status,(0,2))
                self.assertEqual(joint[i,k,s],fit.success)

    def test_portable_result(self):
        data = p.read(p.PUBLIC)
        p.verify(data)
        for edit in ({'source':'invalid'}, {'private_rows':[]}, {'id':750}):
            with self.assertRaises(ValueError):
                p.verify(dict(data,**edit))
        data['groups']['early']['base']['pass_q']['months'] = 9
        with self.assertRaises(ValueError):
            p.verify(data)


if __name__ == '__main__':
    unittest.main()
