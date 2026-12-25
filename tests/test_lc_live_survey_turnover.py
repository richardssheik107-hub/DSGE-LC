import unittest
from itertools import product

import numpy as np

from scripts.lc_evidence import live_survey_turnover as t


class SurveyTurnover(unittest.TestCase):
    def test_steel_is_the_flow_total(self):
        q,half = np.array([80.,120.]),np.array([5.,.5])
        x = np.array([[4.,6.,12.,10.],[12.,7.,1.,1.]])
        for m in t.prior.MODES:
            a,b = t.batches(q,half,x,'matched',m)
            np.testing.assert_allclose(a.sum(1),q)
            np.testing.assert_allclose(a,b)
            lo,hi = t.batches(q,half,x,'band',m)
            self.assertTrue((lo<=a).all() and (hi>=b).all())
            # Each individual component extremum is attained at a corner,
            # not necessarily at the same corner as the others.
            values = []
            for corner in product([-.5,.5],repeat=4):
                for sign in [1,-1]:
                    flow = (q+sign*half)[:,None]
                    if m=='routes':
                        flow = flow*(x+corner)/(x+corner).sum(1,keepdims=True)
                    values.append(flow)
            np.testing.assert_allclose(np.min(values,axis=0),lo)
            np.testing.assert_allclose(np.max(values,axis=0),hi)

    def test_contiguous_history(self):
        x = np.arange(1.,25.)[:,None]
        stock = np.full(3,10.)
        data = stock,stock,stock,x,x,np.array([1,2,23])
        for h,n in [(2,0),(3,1),(6,2),(24,2)]:
            self.assertEqual(t.full.design(data,.2,h,'common',True)[-1],n)

    def test_certified_panel(self):
        r = t.validate(t.read(t.OUT))
        self.assertEqual([sum(c['status'][i]=='possible' for c in r['cases'])
                          for i in range(7)],[0,0,0,0,3,8,8])
        self.assertEqual([sum(c['omissions'][k][0] for c in r['cases'])
                          for k in ['2','6','12','20']],[176,173,108,0])
        r['cases'][2]['omissions']['2'][0] += 1
        with self.assertRaises(ValueError):
            t.validate(r)
