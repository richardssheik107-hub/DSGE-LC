import unittest
from types import SimpleNamespace

import numpy as np

from scripts.lc_evidence import dispatch_hours_strip as e


class StripChecks(unittest.TestCase):
    def test_roles(self):
        x,v = [[np.ones((8**j,n)) for j in range(5)] for n in (27,32)]
        d,r = e.specs(x,v,[.15,.12])
        self.assertEqual(np.count_nonzero(r),3)
        for i in (0,1):
            self.assertEqual(e.s.high(d[i].transition),0.)
            np.testing.assert_array_equal(d[i+2].transition[0],np.tile(-r[i],(8,1)))
            self.assertEqual(e.s.high(d[i+2].transition[1:]),0.)

    def test_opening(self):
        x,v = [[np.ones((8**j,n)) for j in range(5)] for n in (27,32)]
        _,r = e.specs(x,v,[.15,.12])
        self.assertEqual(r[0,0],r[0,23])
        self.assertEqual(r[1,1],.12)
        self.assertEqual(r[2:].sum(),0.)

    def test_valuation(self):
        def alloc(x,u):
            a = x[:,0]
            return dict(spot=a,q=a,plant_stock=a,planned=a,forward=2*a,gate_out=a,
                        c=a,ds=a,q_sc=a,q_mica=a,q_salt=a,consumption=np.ones((len(a),4)))
        t = SimpleNamespace(allocation=alloc,m=SimpleNamespace(p=SimpleNamespace(gamma=[1]*4)))
        x = [np.ones((8**j,27))*3**j for j in range(5)]
        for j in (1,2):
            a = e.preview(t,x,x,j)
            np.testing.assert_allclose(a[:,8:10],0.)
            np.testing.assert_allclose(a[:,10:13],np.tile(np.log([2,6,18]),(8**j,1)))
            np.testing.assert_allclose(a[:,13:],np.log(3.))

    def test_receipt(self):
        e.verify(e.read(e.PUBLIC))
