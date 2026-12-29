import unittest
import numpy as np

from scripts.lc_evidence import dispatch_parent_stock as m


def sample():
    a=.99
    z=dict(a=a,share=.35,u=2.,k=1.,storage_linear=.02,storage_quadratic=.12,Q=1.,reserve=.1,
           free0=.2,free=.25,batch=.5,flex=.448,S=.45,held=.1,Q2=np.ones(8),batch2=.55*np.ones(8),
           reserve2=.2*np.ones(8),flex2=.45*np.ones(8),w=np.linspace(1.,8.,8)/36,mass=.98,value=1.,
           tol=1.e-8,gtol=1.e-8,itol=1.e-8,volume=.3,position=-.3,interval=0.,F=1.01,P=1.,
           cover=.4,root_stock=.4,lag=1.,cover_lo=.39,cover_hi=.41,cover_raw_lo=.38,cover_raw_hi=.42,
           root_free_floor=.04,qref=1.,pref=1.,g=0.)
    z['P']-=m.gradient(z,z['free'],z['flex2'],z['value'])
    return z


class TestParent(unittest.TestCase):
    def test_recover_at_original(self):
        z=sample()
        self.assertEqual(m.node(z,(.445,.455)),dict(hits=[True]*6,required=0.))

    def test_frozen_coverage_can_be_too_low(self):
        z=sample()
        r=m.node(z,(.465,.475))
        self.assertEqual(r['hits'][:4],[False,True,False,True])
        self.assertAlmostEqual(r['required'],.015)

    def test_shipments_and_protected(self):
        self.assertFalse(m.node(sample(),(.1,.15))['hits'][3])
        self.assertFalse(m.node(sample(),(.9,1.1))['hits'][3])
        self.assertTrue(m.node(sample(),(.21,.22))['hits'][3])
        self.assertLess(m.node(sample(),(.21,.22))['required'],0.)

    def test_bound_direction(self):
        z=sample()
        self.assertEqual(m.limits(z),(0.,1.01+1.e-8))
        z.update(position=.3,value=1.02)
        self.assertEqual(m.limits(z),(1.01-1.e-8,np.inf))
        z.update(position=0.,value=1.01)
        self.assertEqual(m.limits(z),(1.01-1.e-8,1.01+1.e-8))

    def test_monotonic_envelopes_including_hinges(self):
        z=sample()
        vals=[]
        for x in np.linspace(0.,.6,101):
            mx=z['a']*x+z['Q2']-z['batch2']
            lo=m.gradient(z,x,0.,1.)
            hi=m.gradient(z,x,mx,1.)
            g=m.gradient(z,x,mx*np.linspace(.1,.9,8),1.)
            self.assertTrue(lo<g<hi)
            vals.append((lo,hi))
        self.assertTrue((np.diff(np.array(vals),axis=0)>0.).all())
        z['k']=.01
        with self.assertRaises(ValueError):
            m.feasible(z,.1,.6,(1.,1.))

    def test_intersection_in_middle(self):
        z=sample()
        self.assertTrue(m.feasible(z,.02,.69,(1.,1.)))
        self.assertFalse(m.feasible(z,.68,.69,(1.,1.)))
        self.assertTrue(m.feasible(z,.68,.69,(1.,np.inf)))

    def test_inventory_threshold(self):
        z=sample()
        z['P']=5.
        self.assertTrue(m.feasible(z,0.,1.,(1.,1.)))
        self.assertFalse(m.feasible(z,.00001,1.,(1.,1.)))
        self.assertFalse(m.feasible(z,0.,.01,(8.,8.)))
