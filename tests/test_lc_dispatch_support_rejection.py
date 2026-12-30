import unittest

import numpy as np

from scripts.lc_evidence import dispatch_support_rejection as r


class Rejection(unittest.TestCase):
    def test_vertex(self):
        h = np.array([[-2.,2.,0.]])
        price = np.array([1.])
        g = r.losses(h,np.array([[.9,1.1,1.]]),price,2.)
        self.assertEqual(float(g.max()),0.)
        g = r.losses(h,np.array([[1.1,.9,.8]]),price,2.)
        np.testing.assert_allclose(g,.4)

    def test_independent_valuations(self):
        with self.assertRaises(ValueError):
            r.losses(np.ones((2,3)),np.ones((2,3)),np.ones(2),2.)

    def test_block_accounting(self):
        row = dict(peak=1.,node=7,row=11,blocked=[7],rest=.1,noquote=.1,actual=True,
                   gain=[.8,.1,.01],leaf=.1,excess=[7])
        a = r.combine([row,dict(row,node=8,rest=.9)],.8,.4,0)
        self.assertEqual(a['same_family'],1)
        self.assertEqual(a['overlap'],1)
        self.assertEqual(a['sole'],1)
        self.assertEqual(a['position'],2)
        self.assertEqual(a['others_above_gate'],2)

    def test_signed(self):
        r.verify(r.read(r.PUBLIC))
