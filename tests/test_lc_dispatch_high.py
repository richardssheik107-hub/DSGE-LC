from copy import deepcopy
import unittest
import numpy as np
from scripts.lc_evidence import dispatch_high_release as high


class OpeningTest(unittest.TestCase):
    def setUp(self):
        self.data=[]
        for pair in range(8):
            v=np.ones((3,8,4))
            v[:,:,2]=1 if pair==0 else -1
            if pair==1:
                v[:,:,2]=0
            v[2,:,1]=-1
            self.data.append(dict(pair=pair,passed=True,means=v.mean(1).tolist(),paths=v.tolist()))

    def test_branch_count_and_change(self):
        s,y=high.pool(self.data)
        self.assertEqual(s['pooled_draw'],[True]*3)
        self.assertEqual(s['pairs_draw'],[6]*3)
        self.assertEqual(s['branch_stock'],dict(build=[8]*3,flat=[8]*3,draw=[48]*3))
        self.assertEqual(s['pair0_disagreement'],[1]*3)
        self.assertEqual(s['switches'],[0,1])
        self.assertEqual(y[-1,2],-5/8)

    def test_incomplete_pair_not_averaged(self):
        bad=deepcopy(self.data)
        bad[4]=dict(pair=4,passed=False)
        self.assertEqual(high.pool(bad),(None,None))
        with self.assertRaises(ValueError):
            high.pool(self.data[:7])
        with self.assertRaises(ValueError):
            high.pool([self.data[0]]*8)

    def test_changed_mean(self):
        v=deepcopy(self.data)
        v[0]['means'][1][2]+=.1
        with self.assertRaises(AssertionError):
            high.pool(v)
