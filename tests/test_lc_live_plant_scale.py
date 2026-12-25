import unittest
from copy import deepcopy
import numpy as np

from scripts.lc_evidence import live_plant_scale as h


class PlantIntensity(unittest.TestCase):
    def test_days(self):
        days = np.array([h.length(m) for m in ('2024-01','2024-02','2024-03','2025-02')])
        np.testing.assert_array_equal(days,[31,29,31,28])
        q = days[:,None]*np.ones((4,3))*np.exp(.03*np.arange(4))[:,None]
        s = h.slope(q,.7*np.ones_like(q),days)
        self.assertAlmostEqual(s['monthly'],.03)
        self.assertLess(s['low'],.03)
        self.assertGreater(s['high'],.03)

    def test_stock_has_no_calendar_factor(self):
        a = h.adjusted(np.array([0.,.05,-.04,.03,1.]),.1,.02)
        np.testing.assert_allclose(a,[0.,.17,-.02,.03,np.exp(-.1)])
        now = np.array([[1.,1.,1.,1.]])
        d = np.log(31./28)
        gap,bad = h.balance(now,now,d,0.,.99)
        self.assertAlmostEqual(gap,3./28)
        self.assertFalse(bad)

    def test_no_omission(self):
        doc = h.validate(h.read(h.OUT))
        bad = deepcopy(doc)
        bad['runs'][0]['stats']['checked'] -= 16
        with self.assertRaises(ValueError):
            h.validate(bad)
