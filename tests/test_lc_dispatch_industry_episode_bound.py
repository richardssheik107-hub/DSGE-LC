import unittest
import numpy as np
from scripts.lc_evidence.dispatch_industry_episode_bound import bounds


class Bounds(unittest.TestCase):
    def test_one_block(self):
        x = [np.full((64,1),v) for v in (4.,-1.,3.)]
        b = bounds(x)
        np.testing.assert_array_equal(b['any'].ravel(),[6,2,-1,0])
        np.testing.assert_array_equal(b['block'].ravel(),[6,2,3,0])

    def test_must_link(self):
        a = np.tile(np.arange(8),8)
        b = 7-np.repeat(np.arange(8),8)
        v = bounds([a[:,None],b[:,None]])
        self.assertEqual(v['any'][0,0],7.)
        self.assertEqual(v['unshared'][0,0],0.)

    def test_delayed_after_free_date(self):
        a = np.tile(np.arange(8),8)
        b = 7-np.repeat(np.arange(8),64)
        v = bounds([a[:,None],np.full((64,1),20.),b[:,None]])
        self.assertEqual(v['any'][1,0],7.)
        self.assertEqual(v['block'][1,0],7.)
