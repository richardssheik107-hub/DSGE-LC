import itertools
import unittest

import numpy as np

from scripts.lc_evidence import cross_outlook as c
from scripts.lc_evidence.record import read


class TestMatchedSources(unittest.TestCase):
    def test_calendar_bounds(self):
        dates = ['2021-01','2021-02','2022-01','2022-02','2023-01']
        x = np.array([1.,-2.,3.,2.,.7])
        y = np.array([1.,2.,4.,2.,3.])
        z = np.stack([y,-.25*y,y+.1*x])
        for by_month in (False,True):
            def within(a):
                v = np.array(a,dtype=float)
                for idx in ([[0,2,4],[1,3]] if by_month else [list(range(5))]):
                    v[idx] -= v[idx].mean()
                return v
            p,q = within(x),within(y)
            scale = np.linalg.norm(p)*np.linalg.norm(q)
            tests = [p@within(v)/scale for v in itertools.product(*z.T)]
            np.testing.assert_allclose(c.envelope(x,z,y,dates,by_month),[p@q/scale,min(tests),max(tests)])

    def test_forecast(self):
        p = np.array([1.,2.,-.1,.3])
        y = np.array([1.02,.9,1.,1.07])
        f = np.array([1.03,.8,1.,1.05])
        t = c.relate(p,np.log(y),np.log(f))
        self.assertAlmostEqual(t['mae'],100*np.mean(abs(y-f)))
        self.assertAlmostEqual(t['total'],np.corrcoef(p,np.log(y))[0,1])

    def test_reports(self):
        v = c.validate(read(c.OUT))
        self.assertEqual(v['actual_conflict'],['2025-04'])
        self.assertEqual(v['panels']['overlap']['n'],11)
        v['panels']['all']['cases']['linked']['forecast'] += .05
        with self.assertRaises(ValueError):
            c.validate(v)
