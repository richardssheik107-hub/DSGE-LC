import unittest
import numpy as np
from scripts.lc_evidence import dispatch_industry_numeraire as s


class SpotRemoval(unittest.TestCase):
    def test_free_origin(self):
        v = s.bounds(np.array([[.5]]),np.array([[.1]]))
        self.assertAlmostEqual(v['fixed'][0],.3)
        self.assertEqual(v['free'][0],0.)

    def test_overlapping_corrections(self):
        p = np.array([[0.,.027,.027]])
        v = s.bounds(p,p*0)
        self.assertLess(v['adjacent'][0],.01)
        self.assertAlmostEqual(v['free'][0],.0135)

    def test_common_revision(self):
        errors = np.array([[.01,.04,-.06,.13]])
        v = s.bounds(np.diff(errors),-errors[:,1:])
        self.assertAlmostEqual(v['free'][0],0.)
        self.assertGreater(v['fixed'][0],0.)

    def test_origin_fixed_all_dates(self):
        a = np.array([[0.,.4,-.1,.6]])
        v = s.bounds(np.diff(a),-a[:,1:])
        self.assertAlmostEqual(v['fixed'][0],0.)
