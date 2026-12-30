import unittest

import numpy as np

from scripts.lc_evidence import dispatch_support_intersection as scope


class Intersection(unittest.TestCase):
    def test_distinct_entries(self):
        a = np.array([[.03,.04]]*4+[[-.02,0.]]*4).repeat(8,axis=0)
        np.testing.assert_array_equal(scope.screen(a,0.),np.arange(8)>=4)

    def test_minimum_not_sum(self):
        low = np.array([[.1,.01,.04],[.3,.0,.2],[np.inf]*3])
        bill = np.array([[.05,.05],[.1,.2],[0.,0.]])
        r = scope.summary(np.ones(3,dtype=bool),low,low,bill)
        self.assertEqual(r['physical'],2)
        self.assertEqual(r['failed'],1)
        self.assertEqual(r['cut'],2)
        self.assertEqual(r['minimum'],[.1,0.,.04])
        self.assertEqual(r['witness'],[.05,.05])

    def test_no_price_root(self):
        z = np.zeros((2,3))
        r = scope.summary(np.zeros(2,dtype=bool),z,z,z[:,:2])
        self.assertIsNone(r['minimum'])
        self.assertEqual(r['unchanged'],0)

    def test_first_commitment(self):
        v = np.zeros((512,3,11))
        v[:,0,[0,1,4,5,9]] = [1.11,.03,.849,.1,.33]
        band = np.ones((3,2,2))
        scores = np.zeros((512,3))
        scores[:,2] = .08
        z = scope.february(v,band,np.array([True]),scores,scores)
        self.assertAlmostEqual(z['first'],.08)
        self.assertEqual(z['strict'],z['tight'])

    def test_public(self):
        self.assertEqual(len(scope.verify(scope.read(scope.PUBLIC))),4)
