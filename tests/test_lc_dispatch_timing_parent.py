from unittest import TestCase
import numpy as np
from scripts.lc_evidence import dispatch_timing_parent as m


class MovingParent(TestCase):
    def test_no_change(self):
        w=np.ones((8,32))
        np.testing.assert_array_equal(m.response(w,np.ones((8,32,27)),np.zeros((8,27))),w)

    def test_common_state_own_slope(self):
        H=np.zeros((8,32,27))
        H[:,7,8]=np.arange(8)
        d=np.zeros((8,27))
        d[:,8]=2.
        a=m.response(np.zeros((8,32)),H,d)
        np.testing.assert_array_equal(a[:,7],2*np.arange(8))
        d[3,8]=0.
        with self.assertRaises(ValueError):
            m.response(np.zeros((8,32)),H,d)

    def test_rows(self):
        x=np.zeros(32)
        x[7],x[10],x[23]=-.2,.1,-.3
        p=m.metrics(x)
        self.assertEqual((p['row'],p['limit'],p['E35'],p['quote']),(23,.3,.2,.1))

    def test_descent(self):
        row=dict(limit=.1,domain=True,switches={})
        self.assertTrue(m.acceptable(row,.2))
        self.assertFalse(m.acceptable(row,.1))
        self.assertFalse(m.acceptable(dict(row,domain=False),.2))
        self.assertFalse(m.acceptable(dict(row,switches={'flex':1}),.2))

    def test_certificate(self):
        z=m.read(m.PUBLIC)
        m.verify(z)
        z['rolling']=True
        with self.assertRaises(ValueError):
            m.verify(z)
