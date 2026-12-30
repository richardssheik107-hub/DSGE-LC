import unittest
import numpy as np
from scripts.lc_evidence import dispatch_formula_gate as g


class TestGate(unittest.TestCase):
    def test_partial(self):
        self.assertFalse(g.admit({'a':{'available':False}})['expand'])

    def test_same_address(self):
        x = np.ones((8,23))
        x[:4,1] = 0.
        x[4:,9] = 0.
        a = g.compare(x,np.ones(6))
        self.assertEqual(a['joint'],4)
        self.assertEqual(a['joint_mark'],0)
        self.assertAlmostEqual(a['support'],.99)

    def test_no_averaging(self):
        def row(level,loss):
            r = dict(energy=loss,common=loss,absolute=[loss]*4)
            return dict(tech=dict(gap=level),close=r,settle=r)
        target = {d:dict(old=row(1.,1.),new=row(.5,.5),available=True) for d in g.p.ref.NEW}
        self.assertTrue(g.admit(target)['expand'])
        target[g.p.ref.NEW[1]]['new']['close']['energy']=1.1
        self.assertFalse(g.admit(target)['expand'])

    def test_public(self):
        g.verify(g.read(g.PUBLIC))
