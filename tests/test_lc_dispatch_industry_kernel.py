import unittest
from itertools import product
import numpy as np
from scripts.lc_evidence import dispatch_industry_kernel as k


class Weights(unittest.TestCase):
    def test_brute_enumeration(self):
        p = np.array([[.4,.8,.6,.2],[1.,2.,.4,.1]])
        r = np.array([2.,5.])
        low,high = k.capped(p,r)
        for j in range(len(p)):
            scores = [np.average(p[j],weights=w) for w in product([1.,r[j]],repeat=4)]
            self.assertAlmostEqual(min(scores),low[j])
            self.assertAlmostEqual(max(scores),high[j])

    def test_equal(self):
        x = np.array([[4.,5.,6.],[3.,3.,3.]])
        lo,hi = k.capped(x,np.array([1.,2.]))
        np.testing.assert_allclose(lo,hi)
        np.testing.assert_allclose(lo,[5.,3.])

    def test_invalid(self):
        with self.assertRaises(Exception):
            k.capped(np.ones((2,8)),np.array([1.,.9]))
