import unittest
from pathlib import Path
import numpy as np
from scripts.lc_evidence import dispatch_six as s


class SixTest(unittest.TestCase):
    def test_high_then_low(self):
        self.assertEqual(s.order([2.,1.,3.,3.,1.,1.,2.]),[2,1,0,3,4,5,6])
        self.assertEqual(s.EDGES,599184)
        for x in ([0.]*7,[1.]*6,[1.,2.,3.,4.,5.,6.,np.nan]):
            with self.assertRaises(ValueError):
                s.order(x)

    def test_width(self):
        item=dict(raw=[0.]*7,score=[1.]*7,merit=1.,limit=1.,alpha=0.)
        s.trace(dict(trace=[item]))
        item['score'].pop()
        with self.assertRaises(ValueError):
            s.trace(dict(trace=[item]))

    def test_missing_child(self):
        with self.assertRaises(ValueError):
            s.graft(([0]*6,[0]*6),Path('.'),dict(children=[{}]*7))

    def test_truncated(self):
        with self.assertRaises(ValueError):
            s.layout([None]*6,[None]*6)
