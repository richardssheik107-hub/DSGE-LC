"""Month-of-year projections, calendar cuts and archive integrity."""
from copy import deepcopy
import unittest

import numpy as np

from scripts.lc_evidence import calendar_split as cal
from scripts.lc_evidence.record import read


class Calendar(unittest.TestCase):
    def test_regression(self):
        rng = np.random.default_rng(111)
        labels = np.arange(33)%12
        a = rng.normal(size=(33,2))
        dummies = np.eye(12)[labels]
        beta,_,_,_ = np.linalg.lstsq(dummies,a,rcond=None)
        remain = a-dummies@beta
        r = cal.contrast(a,labels)
        self.assertAlmostEqual(np.corrcoef(remain.T)[0,1],r['residual'])
        self.assertAlmostEqual(np.corrcoef(a.T)[0,1],r['inside']+r['across'])
        shifted = a+dummies@rng.normal(size=(12,2))
        self.assertAlmostEqual(cal.contrast(shifted,labels)['residual'],r['residual'])
        panel = cal.contrast(np.stack([a,shifted]),labels)
        np.testing.assert_allclose(panel['residual'],r['residual'])

    def test_boundaries(self):
        x = np.arange(69.)[:,None]**np.array([2,3])
        for k in cal.CUTS:
            y = x.copy()
            y[k:] += 100
            for lo,hi in ((0,k),(k,69)):
                a,g = cal.window(x,lo,hi)
                np.testing.assert_array_equal(a,cal.window(y,lo,hi)[0])
                self.assertEqual(len(g),hi-lo-1)
                self.assertEqual(g[0],(lo+1)%12+1)
                self.assertEqual(g[-1],(hi-1)%12+1)
                self.assertGreaterEqual(np.bincount(g)[1:].min(),2)

    def test_degenerate(self):
        with self.assertRaises(ValueError):
            cal.contrast(np.zeros((24,2)),np.arange(24)%12)
        with self.assertRaises(ValueError):
            cal.contrast(np.eye(3,2),[1,1,2])
        with self.assertRaises(ValueError):
            cal.contrast(np.full((24,2),np.nan),np.arange(24)%12)

    def test_validation(self):
        original = cal.validate(read(cal.OUT))
        for key in ('paths','signature','policy'):
            x = deepcopy(original)
            x[key] = None
            with self.assertRaises(ValueError):
                cal.validate(x)
        x = deepcopy(original)
        x['monthly']['rows'][0]['inside'] += .05
        with self.assertRaises(ValueError):
            cal.validate(x)
        x = deepcopy(original)
        x['results'].pop()
        with self.assertRaises(ValueError):
            cal.validate(x)
