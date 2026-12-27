import unittest
import numpy as np
from scripts.lc_evidence import dispatch_demand_clock as d


class ClockTests(unittest.TestCase):
    def test_timing_and_interaction(self):
        a=np.array([-1.,1.])
        x=a[:,None]
        y=a[None,:]
        m=np.zeros((22,2,2,4))
        m[:,:,:,0]=x+2*y+x*y
        m[:,:,:,1]=-x+3*y+4*x*y
        s=d.separate(m)
        self.assertEqual(s['terms'],[-1.,6.,4.])
        self.assertEqual(s['opening']['positive'][:2],[22,0])
        self.assertEqual(s['target']['price_and_output_up'],22)
        self.assertEqual(s['combined'],9.)

    def test_opposite_between_and_within_date(self):
        v=np.arange(22.)[:,None,None]
        y=np.array([-1.,1.])[None,:,None]
        a=np.zeros((22,2,2,4))
        a[:,:,:,0]=v+y
        a[:,:,:,1]=-v+y
        m=d.separate(a)
        self.assertGreater(m['within'],0.)
        self.assertLess(m['combined'],0.)

    def test_parent_subtracted_in_both_columns(self):
        p=np.arange(22.)
        x=np.zeros((22,2,2))
        x[:,0,0]=3*p
        x[:,1,0]=p
        x[:,0,1]=p
        x[:,1,1]=2*p
        z=d.endpoint(x)
        np.testing.assert_allclose(z['parts'],np.var(p)*np.array([[3,-6],[-1,2]]))
        self.assertAlmostEqual(z['dated'],-2*np.var(p))

    def test_missing_date_not_permitted(self):
        with self.assertRaises(ValueError):
            d.endpoint(np.zeros((21,2,2)))
        with self.assertRaises(ValueError):
            d.separate(np.zeros((21,2,2,4)))
