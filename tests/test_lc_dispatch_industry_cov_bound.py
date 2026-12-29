import unittest
from itertools import product

import numpy as np

from scripts.lc_evidence import dispatch_industry_cov_bound as audit


class CovarianceBounds(unittest.TestCase):
    def test_shared_bounds_and_witnesses(self):
        # Month 3 is absent, month 4 reads three consecutive shocks.
        rng = np.random.default_rng(876)
        dates = [1,2,4,5]
        for _ in range(5):
            blocks = [rng.normal(size=(m,2)) for m in (4,4,8,4)]
            limits = audit.bound(blocks,dates,2)
            attainable = []
            for a,b,c,d,e,f in product(range(2),repeat=6):
                path = np.array([blocks[0][2*a+b],blocks[1][2*b+c],
                                 blocks[2][4*c+2*d+e],blocks[3][2*e+f]])
                attainable.append(np.cov(path.T,ddof=0)[0,1])
            self.assertLessEqual(limits['lower'],min(attainable))
            self.assertGreaterEqual(limits['upper'],max(attainable))
            for key in ('attained_low','attained_high'):
                self.assertLess(min(abs(limits[key]-q) for q in attainable),1.e-12)
            other = audit.bound([b*[1,-1] for b in blocks],dates,2)
            self.assertAlmostEqual(limits['upper'],-other['lower'])
            self.assertAlmostEqual(limits['lower'],-other['upper'])

    def test_zero_width_and_outward_pad(self):
        blocks = [np.tile([3.,7.],(4,1)) for _ in range(3)]
        limits = audit.bound(blocks,[2,3,5],2)
        self.assertEqual(limits,dict(lower=-audit.PAD,upper=audit.PAD,
                                     attained_low=0.,attained_high=0.))
        for a,b in [(0.,'bracketed'),(-audit.PAD,'unresolved'),(audit.PAD,'unresolved'),
                    (-2*audit.PAD,'lower'),(2*audit.PAD,'higher')]:
            self.assertEqual(audit.classify(a,limits),b)

    def test_unequal_branches_and_population_divisor(self):
        blocks = [np.tile([x,-x],(n,1)) for x,n in zip((0.,1.,2.),(4,8,4),strict=True)]
        limits = audit.bound(blocks,[1,2,3],2)
        self.assertEqual(limits['attained_low'],limits['attained_high'])
        self.assertAlmostEqual(limits['attained_low'],-2/3)
        self.assertEqual(audit.classify(-2/3,limits),'bracketed')

    def test_calendar_and_endpoint_deletions(self):
        groups = audit.omissions()
        self.assertEqual({k:len(v) for k,v in groups.items()},audit.TOTALS)
        levels = groups['one_level']
        self.assertEqual([v for v in levels if len(v)==1],
                         [('2024-08',),('2025-03',),('2025-05',),('2026-06',)])
        self.assertIn(('2026-01','2026-02'),levels)
        self.assertNotIn(('2025-03','2025-05'),levels)
        self.assertIn(('2025-03','2025-05'),groups['two_changes'])

    def test_invalid_calendar_and_inputs(self):
        ok = np.zeros((4,2))
        for samples,dates in [([ok,ok],[1,1]),([ok],[1]),([ok,ok[:3]],[1,2]),
                              ([ok,np.full((4,2),np.nan)],[1,3])]:
            with self.assertRaises(ValueError):
                audit.bound(samples,dates,2)
