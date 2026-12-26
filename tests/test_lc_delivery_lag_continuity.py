"""Keep the signed root digit ahead of every successor digit."""
import unittest
import numpy as np

from scripts.lc_evidence import delivery_lag_continuity as c


class SignedHorizon(unittest.TestCase):
    def test_order(self):
        for start in (1,2):
            rows = [[np.full((8**j,4),k) for j in range(start,4)] for k in range(8)]
            merged = c.concatenate(rows)
            for j,z in enumerate(merged,start=start):
                np.testing.assert_array_equal(z[:,0],np.repeat(np.arange(8),8**j))

    def test_missing(self):
        with self.assertRaises(ValueError):
            c.concatenate([[np.zeros((8,4))]]*7)
        with self.assertRaises(ValueError):
            c.concatenate([[np.zeros((8**j,4)) for j in range(1,5)]]*8)
        with self.assertRaises(ValueError):
            c.concatenate([[np.zeros((8**j,4)) for j in range(1,3)]]*8)

    def test_private(self):
        with self.assertRaisesRegex(ValueError,'private'):
            c.release(c.ROOT)
