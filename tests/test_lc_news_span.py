import copy
import unittest

import numpy as np

from scripts.lc_evidence import news_span as ns

nc = ns.nc


class NewsSpan(unittest.TestCase):
    def test_incompatible_variances(self):
        # One shock, equal-variance target but x2 is twice x1 in all responses.
        x = np.array([[-1.],[1.]])
        g = nc.moments([x,2*x],np.ones((2,2)))
        r = nc.bounds([g])
        self.assertLessEqual(r['lower'],.6)
        self.assertAlmostEqual(r['upper'],.6)
        self.assertLessEqual(.6-r['lower'],nc.GAP)
        a = copy.deepcopy(r)
        a['lower'] = .6001
        with self.assertRaises(ValueError):
            nc.verify([g],a)

    def test_multiple_scales(self):
        x = np.array([[1.,0.],[-1.,0.]])
        y = x[:,::-1]
        t = [[1.,.7],[.7,1.]]
        a,b = [nc.moments([x*c,y*c],t) for c in (1.,17.)]
        r = nc.bounds([a,b])
        self.assertLess(r['upper'],nc.GAP)
        bad = copy.deepcopy(r)
        bad['witness'][0][0] = -1.
        with self.assertRaises(ValueError):
            nc.verify([a,b],bad)

    def test_coupling(self):
        x = np.array([[1.,0.],[-1.,0.]])
        item = [nc.moments([x,x[:,::-1]],[[1.,z],[z,1.]]) for z in [.4,-.4]]
        r = nc.bounds(item)
        self.assertLessEqual(r['lower'],.4+1.e-8)
        self.assertGreaterEqual(r['upper'],.4-1.e-8)
        r['weights'] = [0.]*len(r['weights'])
        with self.assertRaises(ValueError):
            nc.verify(item,r)

    def test_calendar(self):
        rng = np.random.default_rng(196)
        a = rng.standard_normal((69,16,4))
        a[:,:,3] = 0.
        a[:-1,4] = a[1:,0]
        h = ns.loadings(a)
        ref = ns.mw.panels(a)
        for k,v in h.items():
            np.testing.assert_allclose(v,ref[k].reshape(-1,4),atol=1.e-13)

    def test_public_certificates(self):
        d = ns.validate(ns.read(ns.OUT))
        tests = [q for g in d['results'].values() for q in g['policies']]
        self.assertEqual(len(tests),45)
        self.assertEqual(sum(len(item['tests']) for item in tests),720)
        self.assertTrue(all(item['tests']['pq']['upper']<1.e-8 for item in tests))
        self.assertGreater(min(item['tests']['futures']['lower'] for item in tests),.19)
