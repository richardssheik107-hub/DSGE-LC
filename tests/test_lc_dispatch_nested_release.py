import numpy as np
from unittest import TestCase
from scripts.lc_evidence import dispatch_nested_release as nested


class OriginalAddress(TestCase):
    def test_full_family_in_original_order(self):
        x=[np.arange(8**i).reshape(-1,1) for i in range(7)]
        v=[a+2 for a in x]
        for depth in nested.DEPTHS:
            for k in (0,1,918,32767):
                X,V=nested.nested(x,v,k,depth)
                for i,(a,b) in enumerate(zip(X,V,strict=True)):
                    self.assertEqual(len(a),8**i)
                    self.assertFalse(np.shares_memory(a,x[6-depth+i]))
                    np.testing.assert_array_equal(b,a+2)
                    if i:
                        np.testing.assert_array_equal(a[:,0]//8,np.repeat(X[i-1][:,0],8))
                self.assertIn(k,X[-2])
                for j in range(8):
                    self.assertIn(k*8+j,X[-1])

    def test_rejects_nonregistered_depth(self):
        with self.assertRaises(ValueError):
            nested.nested([None]*7,[None]*7,1,1)
