from itertools import combinations
import unittest
import numpy as np

from scripts.lc_evidence import dispatch_industry_stock_scale as s


class LevelDispersion(unittest.TestCase):
    def test_no_bridge(self):
        _,inc = s.levels.incidence(['2025-02','2025-03','2025-05','2025-06'])
        self.assertEqual(inc.shape,(4,6))
        self.assertFalse(np.any(inc[:2,3:]))
        self.assertFalse(np.any(inc[2:,:3]))

    def test_full_enumeration(self):
        _,inc = s.levels.incidence(['2025-02','2025-03','2025-05','2025-06','2025-07'])
        y = np.array([-.1,.3,.7,-.35,-.02])
        out = s.inverse(y,2,inc,.0001)
        for k,v in enumerate(out['minimum']):
            sq = min(s.check(y,inc,sum(1<<i for i in ids))
                     for ids in combinations(range(7),7-k))
            self.assertAlmostEqual(sq,v*v,places=13)

    def test_span_endpoints(self):
        # The two original changes cancel under a single middle-level change.
        a = s.spans(np.array([1.,-1.]),1)
        np.testing.assert_array_equal(a[a[:,3]==5],[[2.,0.,0.,5.]])
        self.assertEqual(s.spans(np.array([0.,1.]),3).tolist(),[[0.,0.,0.,0.]])

    def test_originally_constant(self):
        _,inc = s.levels.incidence(['2025-02','2025-03','2025-05','2025-06'])
        out = s.inverse(np.ones(4),2,inc,.5)
        self.assertEqual(out['first_unresolved'],0)

    def test_envelope(self):
        q = s.bound([np.arange(64)/100.,np.ones(64)/10],[1,2])
        self.assertLessEqual(q['witness'],q['upper'])
        self.assertGreaterEqual(q['upper'],.265)
