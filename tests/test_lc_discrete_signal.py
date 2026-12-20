import itertools
import unittest

import numpy as np

from scripts.lc_evidence import discrete_signal as model
from scripts.lc_evidence.record import read


class SignalTests(unittest.TestCase):
    def test_unordered_boxes(self):
        lo = np.array([2.,1.,4.,1.,12.,2.])
        hi = np.array([3.,9.,5.,2.,13.,5.])
        def minimum(k):
            # Exhaust every possible assignment, independently of interval sorting.
            def radius(part):
                parts = [np.array(part)==i for i in set(part)]
                return max(0.,max((max(lo[p])-min(hi[p]))/2 for p in parts))
            return min(radius(a) for a in itertools.product(range(k),repeat=len(lo)))
        for k in (1,2,3):
            self.assertAlmostEqual(model.cost(lo,hi,k),minimum(k))

    def test_unknown_slope(self):
        # Single point covering 0, d and 1-d. The optimum is a quarter at d=1/2.
        v = np.array([[0.,0.,1.],[0.,0.,1.],[0.,1.,0.],[0.,1.,0.]])
        r,cells = model.solve(v,1)
        self.assertAlmostEqual(r['high'],.25)
        self.assertLessEqual(r['high']-r['low'],1.e-7)
        self.assertEqual(cells[0][0],0.)
        self.assertEqual(cells[-1][1],1.)

    def test_three_signs_have_zero_gap(self):
        rng = np.random.default_rng(8)
        z = rng.choice([-1,1],size=(80,3))
        e = z@np.array([.04,.02,.012])
        q = rng.normal(size=80)
        f = .71*q+e
        t = np.stack((f,f,f-q,f-q))
        r,_ = model.solve(t,8)
        self.assertLess(r['high'],1.1e-7)
        self.assertAlmostEqual(r['at'],.71,places=5)

    def test_published_windows(self):
        record = model.validate(read(model.OUT))
        for windows in record['results'].values():
            for group in windows.values():
                u = group['bounds'][1]
                self.assertGreater(u['low'],.001)
                self.assertLessEqual(u['high']-u['low'],1.01e-7)
                self.assertEqual(u['size'],8)
