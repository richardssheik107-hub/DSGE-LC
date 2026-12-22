import copy
import unittest

import numpy as np

from scripts.lc_evidence import summer_routes as s


class SummerTest(unittest.TestCase):
    def test_composition(self):
        v = s.validate(s.read(s.OUT))
        z = v['samples']['average_monthly_32']
        self.assertEqual(z['opposite'],18)
        self.assertEqual(z['counter'],3)
        a = v['summer']['2025-08']
        self.assertAlmostEqual(a['q'],a['daily_q'])
        self.assertEqual(a['rank'],2)
        self.assertAlmostEqual(a['offset']+a['q'],a['contribution'][0])
        for k in ('output','utilization'):
            self.assertGreater(a['sensitivity']['sc'][k][0],0)
            self.assertLess(a['sensitivity']['mica'][k][1],0)
        bad = copy.deepcopy(v)
        bad['summer']['2025-08']['contribution'][1] *= -1.
        with self.assertRaises(ValueError):
            s.validate(bad)

    def test_rounding(self):
        a,b = s.bounds(47,34,.5)
        for i in [46.5,47.5]:
            for j in [33.5,34.5]:
                self.assertTrue(a<=np.log(j/i)<=b)
        with self.assertRaises(ValueError):
            s.bounds(1,2,1)
