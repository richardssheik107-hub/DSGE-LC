import unittest
import numpy as np
from scripts.lc_evidence import dispatch_delay as d


class DelayTest(unittest.TestCase):
    def test_old_and_new(self):
        one,two=np.array([1.,.5]),np.array([.8,.9])
        new,old=.09375*one,.09375*two
        due=.75*one+.25*two
        picked=due-new+.99*old
        np.testing.assert_allclose(d.postpone(due,new-old,picked),new)
        with self.assertRaises(AssertionError):
            d.postpone(due,new-old,picked+.001)

    def test_moving_vs_fixed(self):
        self.assertFalse(d.intersect([.25,.5],[1.,1.],[0.,0.]))
        self.assertTrue(d.intersect([.25,.5],[1.,0.],[0.,1.]))
        self.assertFalse(d.intersect([.25,.5],[1.,1.],[.1,.1]))
        self.assertFalse(d.intersect([.25,.5],[1.,1.],[.1,.25],margin=0.))
        self.assertTrue(d.intersect([.25,.5],[1.,1.],[0.,.25],margin=0.))
        self.assertFalse(d.intersect([-.1],[0.],[0.]))

    def test_mismatch_can_already_be_too_high(self):
        x=np.array([1.,1.,1.])
        y=np.array([1.1,.5,-.1])
        z=np.zeros(3)
        result=d.bound(x,y,z,x,np.ones(3,dtype=bool))
        self.assertEqual([result[k] for k in ('level_match','already_above','still_below')],[1]*3)
        self.assertEqual(result['can_turn_positive'],3)
