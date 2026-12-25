import unittest
from copy import deepcopy
import numpy as np

from scripts.lc_evidence import live_strata as a


class SortedSamples(unittest.TestCase):
    def test_newest_first(self):
        keys = ['00','07','10','17']
        mass = np.full(4,.25)
        # Lexicographic equal mass with a single offset would give 00 and 10.
        new = a.select(keys,mass,2,.25,'latest')
        self.assertEqual(new.tolist(),[1,1,0,0])

    def test_independent(self):
        keys = ['00','07','10','17']
        w = np.full(4,.25)
        draw = a.select(keys,w,2,np.array([.1,.9]),'stratified')
        self.assertEqual(draw.tolist(),[1,0,0,1])
        with self.assertRaises(ValueError):
            a.select(keys,w,2,.25,'stratified')

    def test_all_attempts(self):
        doc = a.validate(a.read(a.OUT))
        bad = deepcopy(doc)
        bad['cases'][1]['panels'][0]['complete'] = not bad['cases'][1]['panels'][0]['complete']
        with self.assertRaises(ValueError):
            a.validate(bad)
