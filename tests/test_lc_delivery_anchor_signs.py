import unittest
import numpy as np
from scripts.lc_evidence import delivery_anchor_signs as a


class Anchor(unittest.TestCase):
    def test_population(self):
        for n in (64,512):
            x = np.zeros((n,7))
            x[:,0] = -1.e-10
            x[:17,2] = -1.
            x[-19:,2] = .5
            r = a.measure(x)
            self.assertEqual(r['down'][0],0)
            self.assertEqual(r['down'][2],17)
            self.assertEqual(r['up'][2],19)
            self.assertAlmostEqual(r['mean'][2],-7.5/n)
        for n in (0,8,63,65,511,513):
            with self.assertRaises(ValueError):
                a.measure(np.zeros((n,7)))

    def test_inconsistent_load(self):
        bad = np.ones((64,7))
        with self.assertRaises((AssertionError,ValueError)):
            a.measure(bad)
        bad[:,6] = 0.
        a.measure(bad)
        bad[-1,1] = np.nan
        with self.assertRaises(ValueError):
            a.measure(bad)

    def test_no_partial_family(self):
        with self.assertRaises(ValueError):
            a.collect(None,0.,[None]*7)
