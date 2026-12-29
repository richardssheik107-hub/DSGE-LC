from itertools import product
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_industry_level_error as a


class LevelAudit(unittest.TestCase):
    def test_level_incidence_and_gap(self):
        levels,m = a.incidence(a.prior.DATES)
        self.assertEqual(len(levels),24)
        move = {d:{t:int(v) for t,v in zip(a.prior.DATES,col,strict=True) if v}
                for d,col in zip(levels,m.T,strict=True)}
        self.assertEqual(move['2025-03'],{'2025-03':1})
        self.assertEqual(move['2025-04'],{'2025-05':-1})
        self.assertEqual(move['2026-01'],{'2026-01':1,'2026-02':-1})
        self.assertEqual(move['2024-07'],{'2024-08':-1})
        self.assertEqual(move['2026-06'],{'2026-06':1})
        self.assertTrue((m.sum(1)==0).all())

    def test_opening_and_closing_slope(self):
        days = ['2024-01','2024-02','2024-04']
        levels,M = a.incidence(days)
        x = np.array([.4,-.3,.8])
        y = np.array([.6,-.8,.2])
        for j in range(len(levels)):
            slope = M[:,j]@(x-x.mean())/3
            for step in (-1.,.2,1.):
                z = np.cov(x,y+M[:,j]*step,ddof=0)[0,1]
                self.assertAlmostEqual(z,np.cov(x,y,ddof=0)[0,1]+step*slope)

    def test_inverse_and_touch(self):
        box = dict(lower=-1.,upper=2.)
        self.assertEqual(a.interval(5.,-3.,box),[1.,2.])
        self.assertEqual(a.interval(-2.,1.,box),[1.,4.])
        self.assertEqual(a.interval(3.,0.,box),[])
        self.assertEqual(a.overlap(a.interval(2.,0.,box),[1.,2.],[2.,3.]),[2.,2.])
        self.assertEqual(a.overlap([],[-4.,1.]),[])
        self.assertEqual(a.overlap([0.,.1],[.2,.3]),[])
        self.assertEqual(a.summarize({'A':[-3.,-1.],'B':[.8,3.],'C':[]})['nearest'],
                         [dict(level='B',delta=.8),dict(level='A',delta=-1.)])

    def test_independent_reverse_calendar(self):
        rng = np.random.default_rng(879)
        dates = [1,3,4,5]
        for _ in range(3):
            z = [rng.normal(size=(n,2)) for n in (4,4,8,4)]
            low,high = a.reverse(z,dates,2)
            q = a.prior.bound(z,dates,2)
            self.assertAlmostEqual(low,q['lower'])
            self.assertAlmostEqual(high,q['upper'])
            for i,j,k,l,m,n in product(range(2),repeat=6):
                path = [z[0][2*i+j],z[1][2*k+l],z[2][4*k+2*l+m],z[3][2*m+n]]
                value = np.cov(np.array(path).T,ddof=0)[0,1]
                self.assertLessEqual(low,value)
                self.assertGreaterEqual(high,value)

    def test_perpendicular_contrast_can_reject_both_margins(self):
        # Model has identical price coordinates. The data's spread cannot
        # be altered by equal slopes. Each single margin alone permits zero.
        blocks = [np.zeros((64,3)),np.zeros((64,3))]
        limits = [dict(lower=-2.,upper=2.)]*3
        result = a.examine(np.ones(3),np.array([1.,0.,1.]),limits,limits[0],blocks,[1,2])
        self.assertTrue(result['close']['spread'])
        self.assertFalse(result['close']['orthogonal'])
        self.assertTrue(result['settle']['orthogonal'])
        self.assertFalse(result['both']['orthogonal'])

    def test_invalid_data(self):
        with self.assertRaises(ValueError):
            a.incidence(['2024-01','2024-01'])
        with self.assertRaises(ValueError):
            a.interval(1.,np.nan,dict(lower=1.,upper=2.))
