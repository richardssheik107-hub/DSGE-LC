import unittest
import numpy as np
from scripts.lc_evidence import dispatch_support_separation as s


class SameAddress(unittest.TestCase):
    def test_zero_and_picking(self):
        y = np.array([[1.,.99,1.,.6,.4]])
        r = s.actions(y,np.array([1.,.99]),np.array([1.,.99]))
        self.assertTrue(r['hold_gate'] and r['hold_output'])
        self.assertEqual(r['fixed']['side'],'flat')
        z = np.array([1.,1.50])
        u = s.actions(y,z,z)
        self.assertFalse(u['hold_output'])
        self.assertEqual(u['free']['side'],'down')
        self.assertEqual(u['fixed']['side'],'none')
        self.assertAlmostEqual(u['free']['bound'],.51)

    def test_output_change(self):
        a = np.array([[1.,.99,1.,.6,.4]])
        z = np.array([1.1,1.09])
        u = s.actions(a,z,z)
        self.assertTrue(u['hold_gate'])
        self.assertFalse(u['hold_output'])

    def test_disjoint(self):
        r = s.movement(np.array([-.2,.1]),np.array([-.09,.3]))
        self.assertEqual(r['side'],'disjoint')
        self.assertAlmostEqual(r['bound'],.09)

    def test_no_different_addresses(self):
        x = np.array([[1.,1.2],[1.1,1.]])
        y = s.classify(x,.99*np.ones(2),1.01*np.ones(2),np.zeros(2))
        self.assertEqual(y['reason'],'pairing')
        self.assertFalse(y['passed'])

    def test_passage_not_interpolation(self):
        x = np.array([[.92,1.],[1.08,1.]])
        y = s.classify(x,.99*np.ones(2),1.01*np.ones(2),np.zeros(2))
        self.assertEqual(y['reason'],'holes')
        self.assertFalse(y['passed'])

    def test_printed_levels(self):
        z = np.array([[[1.,.1],[1.,.1]],[[2.,.1],[2.,.1]]])
        low,hi,y = s.limits((z,0.,True),'display')
        self.assertAlmostEqual(low[0],.9/1.1*np.exp(-.01))
        self.assertAlmostEqual(hi[1],2.1/1.9*np.exp(.01))
        self.assertTrue((y==0).all())

    def test_signed_discrete_sample(self):
        s.verify(s.read(s.PUBLIC))
