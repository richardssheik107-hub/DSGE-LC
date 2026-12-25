import unittest
from copy import deepcopy
import numpy as np

from scripts.lc_evidence import live_anchor_compare as a


class Published(unittest.TestCase):
    def test_child_expectation(self):
        z = np.zeros((4,19))
        z[:,0] = .2
        z[:,4] = .15
        z[:,2] = -.01
        z[:,7] = .007
        z[:,8] = .002
        z[:,3] = -.005
        p,b = np.array([.05,.09]),np.array([.004,.002])
        r = a.stack(z,p,b,[.05,.025])
        np.testing.assert_allclose(r['replace_pq'][:,0],b+.005)
        np.testing.assert_allclose(r['replace_pq'][:,1],p-.05,atol=1.e-14)
        np.testing.assert_allclose(r['notice_price'][:,1],p)
        np.testing.assert_allclose(r['carry'][:,3],b)

    def test_skip_calendar_month(self):
        single,linked = a.deletions(np.array([1,1,0,1,1],bool))
        self.assertEqual(single.shape,(4,4))
        self.assertEqual(linked.shape,(6,4))
        np.testing.assert_array_equal(linked[2],[1,0,1,1])
        np.testing.assert_array_equal(linked[3],[1,1,0,1])

    def test_common_scale(self):
        q = deepcopy(a.validate(a.read(a.OUT)))
        q['cases']['near_6_4.csv']['panels']['initial']['paired']['both']['mse'] += .1
        with self.assertRaises(AssertionError):
            a.validate(q)
