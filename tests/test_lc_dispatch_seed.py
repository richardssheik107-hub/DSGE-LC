import unittest
from unittest.mock import patch
import numpy as np
from scripts.lc_evidence import dispatch_seed as seed


class TestSeed(unittest.TestCase):
    def test_keep_d4(self):
        x=[np.zeros((8**j,27)) for j in range(5)]
        v=[np.zeros((8**j,32)) for j in range(5)]
        class Init:
            def init(self,d,p):
                return x+[None],list(p)+['new']
        f=Init()
        self.assertEqual(seed.start(f,x,v)[-1],'new')
        self.assertEqual(len(v),5)
        np.testing.assert_array_equal(f.s,x[0][0])

    def test_changed_parent(self):
        record=dict(four=1,five=1,stage='consistent',source='a',complete=False)
        with self.assertRaises(ValueError):
            seed.difference(record,dict(record,four=2),None,None)
        change=seed.difference(record,dict(record,stage='child_exception'),None,None)
        self.assertEqual(change,dict(standard='consistent',alternate='child_exception'))

    def test_compare_all_columns(self):
        def record(gap):
            v=np.zeros((2,32))
            v[1,-1]=gap
            return dict(four=1,five=1,stage='root_rejected',source='a',complete=True,
                        renewed=[dict(raw_rows=r.tolist(),scaled_rows=(r/2).tolist()) for r in v])
        with patch.object(seed,'tops',side_effect=[np.zeros((8,32)),np.ones((8,32))]):
            change=seed.difference(record(1.),record(3.),None,None)
        self.assertEqual(change['controls'],1.)
        self.assertEqual(change['raw_rows'],2.)
        self.assertEqual(change['scaled_rows'],1.)
