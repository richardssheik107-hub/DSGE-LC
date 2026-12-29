import unittest
import numpy as np
from scripts.lc_evidence import dispatch_industry_timing_bound as v


class TimingBoundary(unittest.TestCase):
    def test_single_positive_column(self):
        r = .97
        G = v.co._design(16,(r,.45,.8))
        for j in range(4,13):
            c = np.array([7*r*r,-16*r,9])@G[j+1:j+4]/9
            self.assertAlmostEqual(c[5+j],.45)
            self.assertAlmostEqual(c[3+j],-13*r**2/180)
            self.assertAlmostEqual(c[2+j],-7*r**3/45)
            self.assertLessEqual(np.delete(c,5+j).max(),1.e-12)

    def test_omission_preserves_time(self):
        p = (.97,.45,.8)
        n = 15
        q = .97**np.arange(n)
        lo,hi = q.copy(),q.copy()
        lo[6] = hi[6] = 100.
        a = v.witness(lo,hi,p,4,skip=6)
        self.assertEqual(a['cohorts'][9],0.)
        np.testing.assert_allclose(a['stock'],q,rtol=1.e-9)
