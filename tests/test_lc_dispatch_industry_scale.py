"""The diagnosis respects time gaps and all three simultaneous route ratios."""
from unittest import TestCase
import numpy as np
from scripts.lc_evidence.dispatch_industry_scale import extremum, challenge


class Cycles(TestCase):
    def test_two_measured_routes(self):
        x = np.array([[5.,6.],[5.,7.]])
        _,result = challenge(x,x,['a','b'],.97)
        self.assertEqual(set(result),{'sc','mica','free','surviving'})
        self.assertFalse(result['free']['passes'])

    def test_three_way(self):
        lo,hi = np.full((3,3),-10.),np.full((3,3),10.)
        for k in range(3):
            lo[k,k],hi[k,(k+1)%3] = .6,0.
        x,y = np.exp(lo),np.exp(hi)
        r = extremum(x,y,[0,1,2],None)
        self.assertAlmostEqual(r['e'],.3)
        self.assertEqual(len(r['cycle']),3)
        for k in range(3):
            j = [k,(k+1)%3]
            self.assertTrue(extremum(x[:,j],y[:,j],[0,1,2],None)['passes'])

    def test_elapsed(self):
        x = [[10.],[8.1]]
        self.assertTrue(extremum(x,x,[0,2],.9)['passes'])
        self.assertAlmostEqual(extremum(x,x,[0,1],.9)['e'],-np.log(.9)/2)

    def test_free_facility(self):
        x = np.array([[1.,4.,8.],[1.,4.,8.]])
        a = extremum(x,x,[0,1],None)
        self.assertTrue(a['passes'])
        b = x/np.array([[28.],[31.]])
        self.assertTrue(extremum(b,b,[0,1],None)['passes'])
        self.assertFalse(extremum(b,b,[0,1],.97)['passes'])

    def test_empty(self):
        with self.assertRaises(ValueError):
            extremum([[0]],[[1]],[0],None)
