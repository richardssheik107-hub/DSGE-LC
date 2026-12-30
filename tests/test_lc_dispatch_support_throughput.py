import unittest
import numpy as np

from scripts.lc_evidence import dispatch_support_throughput as a


class Scaling(unittest.TestCase):
    def test_all_flows(self):
        panel = np.array([[1.,1.09,1.,.4,.5]])
        case = np.array([1.1,1.1])
        out = a.check(panel,case,case)
        self.assertEqual(out['all']['side'],'flat')
        self.assertEqual(out['flex']['side'],'up')
        self.assertEqual(out['wide']['side'],'flat')

    def test_gate_above_scaled(self):
        panel = np.array([[1.,1.09,1.,.4,.5]])
        target = np.array([1.1,.98])
        out = a.check(panel,target,target)
        self.assertTrue(out['opposite'])
        self.assertAlmostEqual(out['wide']['bound'],.12)
        self.assertEqual(out['wide']['side'],'up')

    def test_below_one(self):
        panel = np.array([[1.,.99,1.,.2,.8]])
        target = np.array([.7,.85])
        out = a.check(panel,target,target)
        self.assertEqual(out['all']['side'],'up')
        self.assertEqual(out['wide']['side'],'flat')

    def test_exact_survival(self):
        panel = np.array([[1.,.99,1.,.2,.8]])
        for q in (.6,1.,1.3):
            target = np.array([q,.99])
            result = a.check(panel,target,target)
            self.assertTrue(result['crosses'])
            self.assertFalse(result['opposite'])
            self.assertEqual(result['all']['side'],'flat')

    def test_random_split(self):
        r = np.random.default_rng(975)
        x,f,h,q = r.uniform(.1,.6,(4,800))
        gate = x+f
        s0 = (gate+h)/a.a.KEEP
        v = np.stack([q,h+q,s0,x,f],1)
        for l,u in ((.9,1.1),(.09,.35),(.21,.23)):
            a.check(v,np.array([l,.52]),np.array([u,.72]))

    def test_signed(self):
        a.verify(a.read(a.PUBLIC))
