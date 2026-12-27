import unittest
import numpy as np
from scripts.lc_evidence import dispatch_stock_reach as r


class ReachTest(unittest.TestCase):
    def test_opposite_customer_changes_and_output_replacement(self):
        x=np.array([[0.,-.1,.2,-.1,1.,.03,.08]])
        ranges=r.options(x,1.05)
        np.testing.assert_allclose(np.array(ranges).reshape(4,2),
                                   [[0.,0.],[-.2,.1],[-.15,.15],[-.12,.18]],atol=r.EPS)
        c=r.classify(x,1.05,.16,np.array([True]))
        self.assertFalse(c['physical']['build'])
        self.assertTrue(c['customer_range']['all_directions'])
        self.assertFalse(c['observed_production']['reaches'])
        self.assertTrue(c['also_no_loss']['inside'])

    def test_no_mixing_different_address_histories(self):
        x=np.array([[-.1,-.1,0.,0.,1.,.01,.01],[.2,.2,0.,0.,1.,.01,.08]])
        item=r.classify(x,1.,.05,np.array([True,False]))
        self.assertFalse(item['physical']['inside'])
        self.assertTrue(item['physical']['reaches'])
        self.assertFalse(item['physical']['all_directions'])
        self.assertTrue(r.classify(x,1.,.3,np.array([True,True]))['physical']['beyond_flex'])

    def test_missing_month_or_wrong_book(self):
        with self.assertRaises(ValueError):
            r.summarize([{}]*10)
        with self.assertRaises(AssertionError):
            r.options(np.array([[.2,.1,0.,0.,1.,.01,.04]]),1.)
