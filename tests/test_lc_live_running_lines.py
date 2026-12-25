import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import live_running_lines_report as r


class Lines(unittest.TestCase):
    def test_mix(self):
        w = np.array([.2,.3,.1])
        v = np.array([.1,-.2,.15])
        for b in [-.05,.03]:
            for arm in ['common','routes']:
                x = r.s.active(w,b,v,arm)
                np.testing.assert_allclose(w@np.exp(x),w.sum()*np.exp(b))
                if arm=='common':
                    np.testing.assert_allclose(x,b)
                else:
                    np.testing.assert_allclose(np.diff(x),np.diff(v))
                    np.testing.assert_allclose(x,r.s.active(10*w,b,v-.2,arm))

    def test_covariance_term(self):
        d = np.ones((10,6))
        y = d[:,:4].copy()
        y[:,1] = 2.
        x = np.ones((10,13))
        x[:,1] = 2.
        x[:,4] = 1.5
        x[:,5] = .5
        v = r.account(y,d,x)
        self.assertEqual(v['split'],[.0625,.0625,-.125])
        x[0,1] = 1.98
        with self.assertRaises(AssertionError):
            r.account(y,d,x)

    def test_reused(self):
        a = deepcopy(r.validate(r.read(r.s.OUT)))
        a['cases'][1]['checks']['plan_only']['digest'] = ''
        with self.assertRaises(ValueError):
            r.validate(a)
