import unittest

import numpy as np

from scripts.lc_evidence import dispatch_support_pickup as b


class Paid(unittest.TestCase):
    @staticmethod
    def book(free=.2,prev=.4):
        i0,w0,w1,res,batch,flex = free,.045,.05,.11,.63,.4
        due = (batch-res)/.75
        s0 = i0+.25*due/b.A+w0
        x = due-w1+b.A*w0
        s = 1.+b.A*s0-x-flex
        return np.array([[1.,s,s0,x,flex,i0,w0,w1,res,batch,prev]])

    def test_original(self):
        v = self.book()
        y = np.array([1.,v[0,1]/v[0,2]])
        for c in b.CASES:
            r = b.evaluate(v,y,y,c)
            self.assertEqual((r['zero'],r['unchanged']),(1,1))

    def test_denominator(self):
        v = self.book()
        for s in (.84,b.A,1.16):
            y = np.array([1.2,s])
            ret,carry = [b.bounds(v,y,y,c)[0][0] for c in b.CASES[1:]]
            self.assertAlmostEqual(carry-ret,(b.A-s)*v[0,6])
            for c in b.CASES:
                b.evaluate(v,y,y,c)

    def test_negative_f0_and_free_stock_not_available(self):
        v = self.book(.001,.002)
        lo,hi = np.array([1.,1.]),np.array([1.1,1.2])
        l,h,_ = b.bounds(v,lo,hi,'fixed')
        p,q,_ = b.bounds(v,lo,hi,'retitle')
        self.assertAlmostEqual(l[0]-p[0],b.A*.001)
        self.assertAlmostEqual(q[0]-h[0],b.A*.002)
        b.evaluate(v,lo,hi,'retitle')

    def test_excluded_is_not_zero(self):
        for y in [np.array([.2,1.]),np.array([1.,.01]),np.array([1.,8.])]:
            for c in b.CASES:
                r = b.evaluate(self.book(),y,y,c)
                self.assertEqual(r['effect']['side'],'none')
                self.assertIsNone(r['effect']['bound'])

    def test_all_corners_and_signs(self):
        v = self.book(.02,.01)
        for s in (.4,.75,1.6,2.,2.8):
            for c in b.CASES:
                for q in (.65,1.,1.3):
                    y = np.array([q,s])
                    b.evaluate(v,y,y+.1,c)

    def test_seal(self):
        b.verify(b.read(b.PUBLIC))
