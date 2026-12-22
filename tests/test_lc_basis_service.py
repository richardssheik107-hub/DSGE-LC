import unittest
import numpy as np

from scripts.lc_evidence import basis_service as bs


class CarryTest(unittest.TestCase):
    def test_records(self):
        v = bs.validate(bs.read(bs.OUT))
        r = v['market']['10th_close_all']
        self.assertEqual((r['n'],r['exact'],r['fixed'],r['short'],r['excess']),(21,1,4,6,14))
        self.assertGreater(r['by_day'],.032)
        self.assertGreater(r['omit_linear'],.042)
        self.assertEqual(v['market']['30d_close_all']['n'],20)
        for z in v['market'].values():
            self.assertLessEqual(z['relaxed_linear'],z['linear']+1e-10)
            self.assertLessEqual(z['short']+z['excess']+z['exact'],z['n'])

    def test_width(self):
        x = np.array([.02,.02,.03,-.02,.1])
        self.assertEqual(bs.maximum_count(x,.01),3)
        self.assertAlmostEqual(bs.constant_gap(x,-.01,.01),.05)
        self.assertAlmostEqual(bs.term_gap(x,np.full(len(x),30),-.01,.01),.05)

    def test_term(self):
        days = np.array([26,26,29,30,31,34])
        linear = days*.003+.01
        self.assertAlmostEqual(bs.term_gap(linear,days,0.,0.),0.)
        linear[0] -= .04
        self.assertAlmostEqual(bs.term_gap(linear,days,-.005,.005),.015)
