import unittest
from copy import deepcopy
from itertools import product

import numpy as np

from scripts.lc_evidence import dispatch_split_report as report


class TestExposure(unittest.TestCase):
    def test_root(self):
        z = np.zeros(27)
        z[0],z[23] = -.125,-.25
        u = report.case.root(z,.125)
        self.assertEqual(u[0],-.1875)
        np.testing.assert_array_equal(u[1:],z[1:])
        self.assertEqual(z[0],-.125)
        with self.assertRaises(ValueError):
            report.case.root(z,-.125)
        z[24] = .25
        with self.assertRaises(ValueError):
            report.case.root(z,.125)

    def test_signal_covariance(self):
        # Different announcement dynamics imply different variances even at equal total news.
        a,b = np.array(list(product([-1.,1.],repeat=2))).T
        for w,variance,cov,count in ((1.,1.04,-.168,0),(.5,.41,.128,2)):
            d0 = w*a
            d1 = .8*d0+(1.-w)*a+w*b
            d2 = .8*d1+(1.-w)*b
            x,y = d1-d0,d2-d1
            self.assertAlmostEqual(float(x@x/4.),variance)
            self.assertAlmostEqual(float(x@y/4.),cov)
            self.assertEqual(int(((x>0.)&(y>0.)).sum()),count)

    def test_joint_signs(self):
        y = np.array([.05,.05,.05,.05])
        x = np.array([[.2,.1,.1,-.2],[-.2,-.1,-.1,.2]])
        self.assertFalse(report.support(x,y,x)['strict']['pb'])
        x[:,3] *= -1.
        self.assertTrue(report.support(x,y,x)['strict']['four'])
        w = report.support(x,y,x+1.)
        self.assertTrue(w['strict']['reference'])
        self.assertEqual(w['positive_branches'],1)

    def test_changed_sign(self):
        x = np.array([[.2,.1,.1,.2],[-.2,-.1,-.1,-.2]])
        y = np.array([.05,.05,.05,.05])
        w = report.support(x,y,x+np.array([0.,0.,0.,1.]))
        self.assertFalse(w['strict']['reference'])
        self.assertTrue(w['strict']['pb'])

    def test_gate_on_matched_roster(self):
        r = dict(gained_positive=3,gains=3,losses=2,
                 old=dict(energy=.4,joint=1,strict=dict(four=2)),
                 new=dict(energy=.4,joint=1,strict=dict(four=2)))
        self.assertTrue(all(report.gates(r).values()))
        for k in ('positive','more','energy','support','direction'):
            v = deepcopy(r)
            if k=='positive':
                v['gained_positive']=2
            elif k=='more':
                v['losses']=3
            elif k=='energy':
                v['new']['energy']+=1.e-9
            elif k=='direction':
                v['new']['joint']=0
            else:
                v['new']['strict']['four']=1
            self.assertEqual([n for n,a in report.gates(v).items() if not a],[k])

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            report.criteria({})
