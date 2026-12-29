import unittest
import numpy as np

from scripts.lc_evidence import dispatch_v2_support as bounds


class GrowthSupport(unittest.TestCase):
    def calc(self,q,obs):
        q = np.array(q,dtype=float).reshape(-1,8)
        h = q.mean(1)
        return bounds.ranges(q,h,obs,bounds.checks.signal.test_cells(q,q*0.+.125,*obs)['output'])

    def test_realization_between_siblings(self):
        r = self.calc([.8,1.2]*4,[100,100,100,100,100,100])
        self.assertEqual((r['group'],r['actual'],r['point']),('between',1,0))
        self.assertGreater(r['gap_grid'],0.)
        self.assertEqual(r['gap'],0.)

    def test_plan_or_execution(self):
        a = self.calc([1.]*8,[110,110,110,110,100,100])
        self.assertEqual((a['group'],a['shifted'],a['point']),('high',1,1))
        b = self.calc([1.]*8,[110,110,90,90,100,100])
        self.assertEqual((b['group'],b['shifted'],b['remainder_side']),('low',0,-1))

    def test_parent_and_base_cannot_move(self):
        r = self.calc([.9]*8+[1.1]*8,[90,90,100,100,100,100])
        self.assertEqual((r['group'],r['common']),('across',0))
        a = self.calc([1.]*8,[110,110,90,90,90,110])
        self.assertEqual((a['group'],a['common']),('hit',0))
