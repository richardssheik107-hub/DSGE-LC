import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import live_joint_clock as y


class CommonHistory(unittest.TestCase):
    def test_separately_admissible(self):
        # Prior and surprise are individually achievable. No one weighting
        # makes a positive prior and an equal negative surprise when they coincide.
        a = np.array([[-1.,-1.],[1.,1.]])
        v = np.array([.6,-.6])
        for k in [0,1]:
            self.assertLessEqual(y.lp.project(a[:,k:k+1],v[k:k+1])['upper'],y.T)
        self.assertAlmostEqual(y.lp.project(a,v)['lower'],.6)

    def test_larger_system_cannot_rescue(self):
        h = {k:np.array([False,True]) for k in y.P['subsets']}
        y.check_sets(h)
        h['complete'][1] = False
        with self.assertRaises(ValueError):
            y.check_sets(h)

    def test_witness(self):
        r = deepcopy(y.validate(y.read(y.OUT)))
        r['cases']['spot_close']['pooled']['early']['pq']['outside'] = 23
        with self.assertRaises(ValueError):
            y.validate(r)
