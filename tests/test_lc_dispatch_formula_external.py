import unittest

import numpy as np

from scripts.lc_evidence import dispatch_formula_external as e


class TestExternal(unittest.TestCase):
    def test_common(self):
        a = e.intervals(np.full(8,.25),1.,.2,.26,.01)
        b = e.intervals(np.full(8,.22),1.,.2,.26,.01)
        self.assertEqual(e.simultaneous(a,b),0)
        self.assertEqual(e.simultaneous(a,a),64)

    def test_discrete(self):
        x = np.ones((8,23))
        x[0,16] = .24
        x[0,8] = 2.
        x[0,0] = .5
        r = e.single(x,1.,{'close':np.ones(6)},.23,.25)
        self.assertEqual(r['band'],1)
        self.assertEqual(r['joint']['close'],{'four':0,'stock_strip':0})

    def test_extra(self):
        x = np.ones((8,23))
        r = e.single(x,2.,dict(close=np.ones(6)),.22,.25)
        self.assertEqual(r['exact'],0)
        self.assertAlmostEqual(r['extra_factor'],2*np.exp(-.01))

    def test_public(self):
        e.verify(e.read(e.PUBLIC))
