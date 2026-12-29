import unittest
import numpy as np

from scripts.lc_evidence import dispatch_industry_roll_support as s


class SamePoint(unittest.TestCase):
    def test_no_mixing(self):
        x = dict(joint=False,basis=True,move=False)
        y = dict(joint=False,basis=False,move=True)
        self.assertFalse(s.filtered([x,y])['joint'])
        self.assertFalse(s.filtered([])['basis'])

    def test_empty_unresolved(self):
        z = dict(joint=True,basis=True,move=True,lower=0.,upper=0.)
        out,_ = s.summary([dict(day='d',outer=z,fixed=[])])
        self.assertEqual(out['outer']['joint'],1)
        self.assertEqual(out['witness']['n'],0)

    def test_shared_second_mark(self):
        z = dict(p0=1.,truth=np.zeros((2,4)),F2=np.ones(8),
                 mass=np.ones((8,3)),ys=[np.ones(34),np.ones(34)])
        q = s.evaluate(z,3,np.zeros(6))
        self.assertTrue(q['outer']['joint'])
        self.assertEqual(len(q['fixed']),2)
        self.assertTrue(all(v['joint'] for v in q['fixed']))
