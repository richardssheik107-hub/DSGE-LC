import unittest

import numpy as np

from scripts.lc_evidence import dispatch_support_carry as a


class GateOrder(unittest.TestCase):
    def test_common(self):
        intervals = [[[2,3]],[[0,4]],[[2,3]]]
        self.assertTrue(a.decreasing(intervals))
        intervals[1] = [[0,1],[4,5]]
        self.assertFalse(a.decreasing(intervals))

    def test_sign_pair(self):
        x = {a.DAYS[0]:[[-3,-2]],a.DAYS[-1]:[[1,4]]}
        r = a.screen(x,dict(zip(x,[1,2])))
        self.assertEqual(r['cross'],1)
        self.assertEqual(r['violation'],1.5)
        self.assertFalse(r['hull'])

    def test_same_quote(self):
        x = {0:[[2,4]],1:[[0,1]]}
        y = a.screen(x,{0:2,1:2})
        self.assertFalse(y['union'])
        self.assertEqual(y['violation'],.5)
        self.assertTrue(a.screen(x,{0:1,1:2})['union'])

    def test_empty(self):
        self.assertFalse(a.screen({0:[],1:[[0,1]]},{0:1,1:2})['union'])

    def test_cash_pickup_floor(self):
        rows = np.array([[1.,.99,1.,.4,.6]])
        v = np.array([.95,.99])
        sol = a.intervals(rows,v,v)
        np.testing.assert_allclose(sol,[[-.02,-.02]])
        self.assertEqual(len(a.intervals(rows,np.array([.2,.99]),np.array([.2,.99]))),0)

    def test_random_geometry(self):
        q,x,f,r = np.random.default_rng(976).uniform(.01,1.,size=(4,1024))
        data = np.column_stack((q,q+.99*r-x-f,r,x,f))
        a.intervals(data,np.array([.7,.7]),np.array([1.2,1.1]))

    def test_union(self):
        u = a.merge([(1.,2.),(1.8,3.),(4.,5.)])
        self.assertEqual(a.intersect(u,[[1.5,4.2]]),[[1.5,3.],[4.,4.2]])

    def test_release(self):
        a.verify(a.read(a.PUBLIC))
