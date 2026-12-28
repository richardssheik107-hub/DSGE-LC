import unittest
import numpy as np
from scripts.lc_evidence import dispatch_quarter_release as q


class CurrentMonthClock(unittest.TestCase):
    def test_gaps_and_years(self):
        t=('2024-02','2025-01','2025-03','2025-05')
        np.testing.assert_allclose(q.adjustments(t),np.log([31/29,1.,28/31,30/31]))
        with self.assertRaises(ValueError):
            q.adjustments(t[::-1])

    def test_execution_is_unchanged(self):
        rng=np.random.default_rng(20261228)
        z=rng.normal(size=(22,4))
        h=rng.normal(size=22)
        a=q.describe(z,np.zeros(22))
        b=q.describe(z,h)
        np.testing.assert_allclose(np.asarray(a['cross'])[:,1],np.asarray(b['cross'])[:,1])
        self.assertAlmostEqual(b['cov']-a['cov'],np.mean((h-h.mean())*z[:,0]))
