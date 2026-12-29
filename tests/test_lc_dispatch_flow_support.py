import unittest
import copy
import numpy as np
from scripts.lc_evidence import dispatch_flow_support as m


def sample(h=1.,q=1.,ds=0.,floor=.1):
    row=np.ones((1,8))
    full=np.array([1.1,1.5,1.2,1.6])[None,:,None]*row[:,None,:]
    return dict(observed=np.array([[100.,100*h,100*q,0.,0.,0.]]),
                stocks=np.array([[100.,0.,100.+100.*ds,0.]]),high=full,w=row/8,
                q_base=row.copy(),ds=row*0.,floor=floor*row,free=.3*row,batch=.4*row,flex=.6*row)


class Checks(unittest.TestCase):
    def test_low_plan_requires_other_branches(self):
        a=sample(h=.85)
        self.assertFalse(m.feasible(a,0,True,0.,0.).any())
        self.assertTrue(m.feasible(a,0,True,None,0.).all())
        self.assertFalse(m.feasible(a,0,True,0.,None).any())
        self.assertAlmostEqual(m.required(a,0,np.zeros((1,8),bool),np.ones((1,8),bool))[0,1],
                               .9-(.85*8-1.)/7.,places=8)

    def test_every_sibling_matters(self):
        a=sample(h=.92)
        self.assertTrue(m.feasible(a,0,True,0.,0.).all())
        a['w'][0]=[.3]+[.1]*7
        self.assertEqual(m.feasible(a,0,True,0.,0.).tolist(),[[False]+[True]*7])

    def test_protect_future(self):
        a=sample(ds=-.2)
        self.assertFalse(m.feasible(a,0,True,None,None).any())
        self.assertTrue(m.feasible(a,0,False,0.,None).all())
        self.assertFalse(m.feasible(a,0,False,None,0.).any())

    def test_slot_ceiling(self):
        a=sample(h=1.,q=1.2,ds=.2)
        self.assertFalse(m.feasible(a,0,False,None,None).any())
        self.assertTrue(m.feasible(a,1,True,0.,0.).all())

    def test_increase_dispatch(self):
        a=sample(ds=-.06)
        self.assertFalse(m.feasible(a,0,True,None,0.).any())
        self.assertTrue(m.feasible(a,0,True,0.,.05).all())
        self.assertFalse(m.feasible(a,0,True,None,.04999).any())

    def test_cannot_cancel_more_than_exists(self):
        self.assertFalse(m.feasible(sample(ds=.62),0,True,None,None).any())
        self.assertTrue(m.feasible(sample(ds=.61),0,True,None,0.).all())

    def test_shared_scale(self):
        a=sample(h=.9,q=1.2)
        a['observed'][0,3]=20.
        self.assertFalse(m.feasible(a,0,True,0.,None).any())
        self.assertTrue(m.feasible(a,0,True,None,None).any())
        b=copy.deepcopy(a)
        b['observed']*=4
        b['stocks']*=4
        np.testing.assert_array_equal(m.feasible(a,0,True,None,None),m.feasible(b,0,True,None,None))

    def test_identity(self):
        self.assertEqual(len(m.verify(m.read(m.PUBLIC))),64)
