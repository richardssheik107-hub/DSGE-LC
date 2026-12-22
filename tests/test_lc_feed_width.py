"""Evaluate witnesses independently of the price-share parameterization."""
from copy import deepcopy
from itertools import permutations
import unittest

import numpy as np

from scripts.lc_evidence import feed_width as fw
from scripts.lc_evidence.record import read


class WidthCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fitted = fw.validate(read(fw.OUT))
        cls.scale = read(fw.sc.OUT)
        cls.front = read(fw.ff.OUT)
        cls.stage = read(fw.sc.st.OUT)
        cls.market, cls.src, cls.caps = fw.ff.sources()

    def test_extrema(self):
        expected = [0.7677445546, 0.7677445546, 0.8697421518, 0.9487333242]
        keys = [f'same_all_peak_4_{k}_direct/short/0.05' for k in ['plants','joint']]
        self.assertEqual(list(self.fitted['cases']), keys)
        for label, group in self.fitted['cases'].items():
            name, w, test = label.split('/')
            old = self.scale['cases'][name]['windows'][w]['floors'][test]['range_bound']
            self.assertGreater(group['free']['initial'], old['ratio'])
            for cap, wanted in zip(fw.PLAN['caps'], expected, strict=True):
                a = group[cap]
                self.assertGreaterEqual(a['leaves'], 2)
                self.assertAlmostEqual(a['upper'], wanted, places=8)
                self.assertAlmostEqual(a['lower'], wanted, places=8)
                self.assertLess(a['upper'], 1.)

    def test_physical_magnitudes(self):
        labels = self.scale['plan']['labels']
        for cell, options in self.fitted['cases'].items():
            name, w, tol = cell.split('/')
            G, T = fw.sc.data(name, w, self.stage, self.market, self.src)
            old, extra = self.front['cases'][name], self.stage['cases'][name]
            H = np.column_stack((old['H'], extra['H']))
            p = np.array(old['r']+extra['r'])
            A = np.sqrt(self.scale['cases'][name]['windows'][w]['terms']['range_bound'])
            for cap, point in options.items():
                sig = np.array([point['columns'].get(label, 0.) for label in labels])
                # Restore original variance units before computing moments and the net book.
                moments = np.square(sig) @ G
                self.assertAlmostEqual(moments[0], self.scale['price_variance'][w], places=10)
                diffs = moments[[1,7,6]]/moments[0] - T[[1,7,6]]
                errors = diffs / np.array([T[1], np.sqrt(T[1]), T[6]])
                self.assertLess(abs(errors).max(), float(tol)+1.e-10)
                self.assertAlmostEqual(A @ sig, point['upper'], places=9)
                positions = (H @ np.square(sig))/(p @ np.square(sig))
                self.assertAlmostEqual(positions.sum(), 0., places=9)
                required = abs(positions).sum()/2
                self.assertAlmostEqual(required, point['need'], places=9)
                if cap != 'free':
                    self.assertLessEqual(required, self.caps[cap]+1.e-9)
                else:
                    self.assertEqual(set(point['columns']), {'ore/sc/2/1', 'stage/1/1'})

    def test_small_simplex(self):
        # The minimum over a capped simplex is attained at a vertex.
        d = np.array([1., 1.5, 2.])
        caps = np.array([.60,.45,.40])
        case, _ = fw.branch(d, np.eye(3), caps)
        vertices = []
        for order in permutations(range(3)):
            x = np.zeros(3)
            for i in order:
                x[i] = min(caps[i], 1.-sum(x))
            vertices.append(d @ np.sqrt(x))
        self.assertAlmostEqual(case['lower'], min(vertices), places=8)
        self.assertAlmostEqual(case['upper'], min(vertices), places=8)
        altered = deepcopy(case)
        altered['tree']['split'] = -1.
        with self.assertRaises(ValueError):
            fw.branch(d, np.eye(3), caps, altered)
        altered = deepcopy(case)
        altered['caps'][0]['0'] = 1.
        with self.assertRaises(ValueError):
            fw.branch(d, np.eye(3), caps, altered)


if __name__ == '__main__':
    unittest.main()
