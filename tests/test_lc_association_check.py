import itertools
import unittest

import numpy as np

from scripts.lc_evidence import association_check as a, delivery_gap as d
from scripts.lc_evidence.record import read


class TestReports(unittest.TestCase):
    def test_other_survey(self):
        data = a.validate(read(a.OUT))
        self.assertEqual(data['reversals'],['2024-08','2025-05'])
        values = a.records()
        self.assertEqual(len({r['url'] for r in values}),17)
        self.assertIsNone(values[8]['jiangxi'])
        self.assertEqual(data['panels']['published']['opposite'],2)
        data['panels']['outlook_overlap']['comparison']['other']['deviation'] += .01
        with self.assertRaises(ValueError):
            a.validate(data)

    def test_box(self):
        x = np.array([3.,4.,5.,2.])
        y = np.array([.2,.4,-1.,.6])
        z = np.array([.6,.1,.3,-.2])
        scale = x.std()*y.std()
        scores = [np.cov(x,choice,ddof=0)[0,1]/scale for choice in itertools.product(*zip(y,z))]
        np.testing.assert_allclose(a.bounds(x,y,z),[min(scores),max(scores)])
        self.assertAlmostEqual(a.coef(x,y),np.corrcoef(x,y)[0,1])
        with self.assertRaises(ValueError):
            a.coef(x,0*y)

    def test_snapshot(self):
        series = ['2024-01-29','2024-02-01','2024-02-28','2024-03-01']
        for near,want in [(False,'2024-01-29'),(True,'2024-02-01')]:
            v = d.calendar(['2024-01','2024-02'],series,near)
            self.assertEqual(v[0][0],want)
            self.assertEqual(v[1][0],'2024-02-28')
        with self.assertRaises(ValueError):
            d.calendar(['2024-03'],series,True)

    def test_two_differences(self):
        q,s = np.array([80.,90.,95.,100.]),np.array([12.,6.,11.,13.])
        w,z,g,b = d.dispatch(q,s,1.)
        np.testing.assert_allclose(w,[96,90,98])
        self.assertLess(z[0],0)
        self.assertGreater(g[0],0)
        np.testing.assert_allclose(g-b,z)
        for a in (1.,.99):
            u = d.dispatch(q,s,a)
            for f in (0.,.24,.3,1.):
                test = d.dispatch(q,s*f,a)
                np.testing.assert_allclose(test[1],u[2]-u[3]*f)
        with self.assertRaises(ValueError):
            d.dispatch(q,s*40,.99)

    def test_private_summary(self):
        v = d.validate(read(d.OUT))
        self.assertEqual(len(v['studies']),12)
        for t in v['studies']:
            self.assertAlmostEqual(t['scaled']+t['flow'],t['output'])
        v['studies'][1]['plan'] = 9.
        with self.assertRaises(ValueError):
            d.validate(v)
