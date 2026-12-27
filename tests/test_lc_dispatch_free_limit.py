"""No use of committed or nonexistent stock when dispatch is changed."""
import unittest
import numpy as np
from scripts.lc_evidence import dispatch_free_limit as calc


class FreeLimitTests(unittest.TestCase):
    def example(self, amount, free=.0, batch=.6, q=1., match=True, physical=0., client=0.):
        x = np.array([[physical,physical-client,client,0.,1.,.01,.4]])
        return calc.admissible(x,np.array([free]),np.array([batch]),np.array([q]),
                               amount,np.array([match]))

    def test_cannot_release_earmarked_goods(self):
        self.assertEqual(self.example(-.05)['physical'][0].tolist(),[1,0,0,0,0])
        self.assertEqual(self.example(-.05,free=.05)['physical'][0].tolist(),[1,0,0,1,1])
        self.assertEqual(self.example(-.11,free=.2)['physical'][0].tolist(),[1,0,0,0,0])

    def test_same_reduction_restores_free_stock_and_must_match_measurement(self):
        self.assertEqual(self.example(.02,q=.95)['seller'][0].tolist(),[1,0,1,0,1])
        self.assertEqual(self.example(-.03,q=.95)['seller'][0].tolist(),[1,0,0,0,0])
        self.assertEqual(self.example(-.03,q=.95,free=.04)['seller'][0].tolist(),[1,0,1,0,1])

    def test_substituted_output_must_cover_batch_even_with_old_stock(self):
        self.assertEqual(self.example(-.05,free=.25,batch=.98,q=.95)['range'][0].tolist(),[1,0,0,0,0])
        self.assertEqual(self.example(-.05,free=.25,batch=.95,q=.95)['range'][0].tolist(),[1,1,1,1,1])

    def test_match_is_branch_specific(self):
        self.assertFalse(self.example(.02,match=False)['physical'].any())
        pair = self.example(.02,physical=.15,client=.15)
        self.assertEqual(pair['range'][0].tolist(),[1,1,1,1,1])
        self.assertEqual(pair['physical'][0].tolist(),[1,0,0,0,0])
        self.assertEqual(pair['seller'][0].tolist(),[1,0,1,0,1])

    def test_invalid_starting_state(self):
        with self.assertRaises(ValueError):
            self.example(0.,free=-.1)
        with self.assertRaises(ValueError):
            self.example(.2,q=0.)
