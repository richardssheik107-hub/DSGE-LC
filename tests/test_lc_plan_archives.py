import unittest

import numpy as np

from scripts.lc_evidence import plan_archives as pa


class SameHistory(unittest.TestCase):
    def test_timing(self):
        x = np.zeros((1,69,3))
        x[0,34,2] = 2.
        x[0,35,1] = 3.
        x[0,33,0] = 4.
        p,l,y,s = pa.times(x)
        self.assertEqual((p[0,0],l[0,0],y[0,0],s[0,0]),(0.,-4.,3.,2.))

    def test_convolution(self):
        ir = np.zeros((69,4,3))
        ir[0,1,1] = 2
        ir[1,1,1] = 3
        eps = np.zeros((2,69,4))
        eps[0,34,1] = 1
        eps[1,35,1] = -1
        values = pa.tangent(ir,eps)
        self.assertTrue(np.array_equal(values[:,35,1],[3.,-2.]))

    def test_demean(self):
        x = np.arange(28)[None,:]+np.array([[3.],[40.]])
        v = pa.metrics([x,-x,2*x+37,x+90])
        np.testing.assert_allclose(v['now'],[1.,.5,.5])
        np.testing.assert_allclose(v['lag'],[-1.,-.5,-.5])

    def test_omission(self):
        v = pa.validate(pa.read(pa.OUT))
        del v['scenarios']['R26']['initial_1']
        with self.assertRaises(ValueError):
            pa.validate(v)
