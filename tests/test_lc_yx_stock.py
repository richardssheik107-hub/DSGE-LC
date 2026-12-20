"""Company evidence on delivery readiness under a conditional inventory mapping."""
from copy import deepcopy
import unittest

from scripts.lc_evidence import yx_stock as yx


class StockTests(unittest.TestCase):
    def test_annual_closure(self):
        hist,q1 = yx.panel()
        self.assertEqual([v['ending_t'] for v in hist],[197.6,225.,433.,453.,225.])
        for v in hist:
            self.assertAlmostEqual(v['opening_t']+v['production_t']-v['sales_t'],v['ending_t'])
        self.assertAlmostEqual(q1,6900.)

    def test_do_not_add_january_twice(self):
        rows = [dict(opening_t=100.,sales_t=198.),dict(opening_t=2.,sales_t=396.)]
        a = yx.limits(rows,[0.,0.],1.)
        self.assertAlmostEqual(a['exposure_min'],99.5+100.)
        self.assertAlmostEqual(a['loss_min'],1.995)

    def test_telescope(self):
        a = yx.limits(yx.panel()[0],[.5]*5,0.)
        self.assertEqual(a['rounding'],6.)
        self.assertAlmostEqual(a['unexplained_min'],7.521)

    def test_q1_direction(self):
        x = yx.result(*yx.panel())
        self.assertAlmostEqual(x['years'][3]['cap_january'],1714.68)
        self.assertGreater(x['q1']['broad'],x['q1']['ratio'])
        self.assertLess(x['q1']['broad'],.752)

    def test_coverage(self):
        v = yx.validate(yx.read(yx.OUT))
        forged = deepcopy(v)
        forged['output']['years'][1]['ratio'] = 0.
        with self.assertRaises(ValueError):
            yx.validate(forged)
        for share in [-.01,1.1]:
            with self.assertRaises(ValueError):
                yx.limits(yx.panel()[0],[.5]*5,share)
