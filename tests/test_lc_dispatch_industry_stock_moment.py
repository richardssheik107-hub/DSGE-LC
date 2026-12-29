from itertools import product
import unittest
import numpy as np
from scripts.lc_evidence import dispatch_industry_stock_moment as s


class MomentCheck(unittest.TestCase):
    def test_upper(self):
        rng = np.random.default_rng(862)
        for _ in range(8):
            b = [rng.normal(size=(n,2)) for n in (4,8,4)]
            obj = s.maximum(b,[1,2,4],2)
            peak = max(np.cov(np.array([b[0][a*2+d],b[1][a*4+d*2+e],b[2][f*2+h]]).T,ddof=0)[0,1]
                       for a,d,e,f,h in product(range(2),repeat=5))
            self.assertLessEqual(obj['witness'],peak+1.e-12)
            self.assertLessEqual(peak,obj['upper']+1.e-12)

    def test_constant_margin(self):
        b = [np.ones((64,2))*[i,3.] for i in range(4)]
        bound = s.maximum(b,range(4))
        self.assertAlmostEqual(bound['upper'],0.)

    def test_masks(self):
        z = np.arange(5.)
        self.assertEqual(s.extremes(z,-z,2)[:2],[10,0])
        self.assertEqual(s.extremes(z,z,1)[:2],[5,5])
