import unittest
import numpy as np
from scripts.lc_evidence import delivery_news_report as r


class Comparison(unittest.TestCase):
    def setUp(self):
        x = np.linspace(-.75,1.,22)
        self.y = np.array([x,x,-x,2*x]).T
        self.arms = {k:self.y.copy() for k in r.ARMS}
        self.arms['direct_550'] = -self.y
        self.mask = np.arange(22)<6

    def test_two_clocks(self):
        self.arms['550'][6:] *= -5.
        small = r.summary(self.y,self.arms,self.mask)
        big = r.summary(self.y,self.arms,~np.zeros(22,dtype=bool))
        for q,n in [(small,6),(big,22)]:
            r.validate_counts(q)
            r.check_table(q,n)
            self.assertEqual(q['covariance']['observed'],'positive')
        self.assertEqual(small['hits']['550']['all'],6)
        self.assertEqual(small['gains']['550_vs_direct']['joint'],'positive')
        self.assertEqual(big['gains']['550_vs_direct']['joint'],'negative')
        with self.assertRaises(ValueError):
            r.check_table(small,22)

    def test_incomplete(self):
        self.mask[0] = False
        self.assertIsNone(r.summary(self.y,self.arms,self.mask))
        with self.assertRaises(ValueError):
            r.summary(self.y,self.arms,self.mask.astype(int))
        self.arms['550'][20,2] = np.nan
        with self.assertRaises(ValueError):
            r.summary(self.y,self.arms,self.mask)

    def test_no_denominator_no_joint_gain(self):
        self.y[:,3] = 0.
        tab = r.summary(self.y,self.arms,self.mask)
        self.assertTrue(all(v is None for v in tab['gains'].values()))
        tab['hits']['550']['pq'] = 7
        with self.assertRaises(ValueError):
            r.check_table(tab,6)
