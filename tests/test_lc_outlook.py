"""Portable tests. Local archives are checked separately by the analysis commands."""
import copy
import itertools
import unittest

import numpy as np

from scripts.lc_evidence import outlook as o, outlook_clock as c, outlook_endpoints as e
from scripts.lc_evidence.record import read


class TestOutlook(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(o.rate('环比下降1.2%')[0],(-1.2,-1.2,.05))
        self.assertEqual(o.rate('环比上升2%-4%')[0],(2,4,0))
        self.assertEqual(o.rate('环比-1%')[0],(-1,-1,.5))
        for s in ('环比下降-2%','环比微增','环比增长4%-1%','环比-100%'):
            with self.assertRaises(ValueError):
                o.rate(s)
        with self.assertRaises(ValueError):
            o.assert_forecast('预计3月',4,'2023-04')

    def test_interval(self):
        x = np.array([-2,3,.7])
        a,b = np.array([.5,-1,0]),np.array([1.1,.8,2])
        t = [v@x for v in itertools.product(*zip(a,b))]
        np.testing.assert_allclose(o.linear_range(x,a,b),[min(t),max(t)])

    def test_nontrading_day(self):
        p = [('01',9.),('02',10.)]
        q = [('03',10.),('05',21.),('06',21.)]
        s = e.endpoints(p,q,'04',.05)
        self.assertAlmostEqual(s[2],0.)
        self.assertGreater(s[1],0.)
        self.assertAlmostEqual(sum(s),np.log(52/3/9.5)+.05)
        t = o.price_parts([9.,10.],[10.,21.,21.],np.exp(-.05),['03','05','06'],'04')
        self.assertGreater(t[3],0.)
        self.assertAlmostEqual(sum(t),sum(s))
        with self.assertRaises(ValueError):
            e.endpoints(p,q[::-1],'04',0.)

    def test_both_sides(self):
        p,q = [('01',8.),('02',12.)],[('03',5.),('05',15.)]
        for day,i in [('00',2),('07',0)]:
            np.testing.assert_allclose(e.endpoints(p,q,day,-.01),[0.,0.,0.,-.01],atol=1e-14)
        a = e.endpoints(p,q,'03',0.)
        np.testing.assert_allclose(a,[.2,-.2,0.,0.],atol=1e-14)
        legs = c.price_windows(10.,p+q,'025',1)
        self.assertAlmostEqual(legs['post'],np.log(3.))
        self.assertAlmostEqual(legs['combined'],np.log(15/8))
        self.assertIsNone(c.price_windows(10.,p+q,'03',1))

    def test_receipts(self):
        v = read(o.OUT)
        stats = o.validate(v)['stats']
        t = e.validate(read(e.OUT))
        for k,r in t['panels'].items():
            self.assertAlmostEqual(np.sum(r['cells']),stats[k]['actual'])
        self.assertEqual(len({s['n'] for s in t['matched']}),1)
        self.assertEqual(len({s['n'] for s in t['errors']}),1)
        for key in ('plan','news','actual','scaled_book'):
            u = copy.deepcopy(v)
            u['summary']['stats']['all'][key] += .1
            with self.assertRaises(ValueError):
                o.validate(u)
        t['panels']['split']['cells'][2][1] += .1
        with self.assertRaises(ValueError):
            e.validate(t)
