import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import live_stock_channels as a


class CustodyMoments(unittest.TestCase):
    def test_contributions(self):
        b = np.array([.3,.1,.5,.9])
        c = np.array([.8,.1,.5+1e-15,.4])
        np.testing.assert_allclose(a.log_slope(c,b)*(c-b),np.log(c/b),atol=1e-14)
        self.assertEqual(a.log_slope(c,b)[1],10.)

    def test_support(self):
        report = a.validate(a.read(a.OUT))
        self.assertGreaterEqual(len(report['cases']),10)
        for row in report['cases']:
            s = row['scores']
            for window in s['none'].values():
                self.assertLess(abs(window['split'][0]),1.e-12)
                self.assertAlmostEqual(sum(window['custody']),sum(window['balance']),places=9)
                self.assertAlmostEqual(sum(window['split']),window['model'],places=9)
                self.assertAlmostEqual(window['model'],s['none']['early']['model'],places=9)

    def test_integrity(self):
        r = deepcopy(a.read(a.OUT))
        r['cases'][0]['scores']['survey']['early']['custody'][0] += .1
        with self.assertRaises(AssertionError):
            a.validate(r)

    def test_direct_enumeration(self):
        rng = np.random.default_rng(445)
        v = rng.standard_normal((4,8,12))
        v[:,:,1] = v[:,:,2:5].sum(2)
        v[:,:,7] = v[:,:,1]-v[:,:,5:7].sum(2)
        v[:,:,10] = v[:,:,8]-v[:,:,9]
        v[:,:,11] = v[:,:,1]-v[:,:,0]
        w = rng.random((6,4))
        w /= w.sum(1)[:,None]
        y = rng.standard_normal((6,2))
        result = a.compare(v,w,y)
        obs = np.tile(v[:,:,:2].reshape(-1,2),(6,1))
        c = np.cov(obs.T,aweights=np.repeat(w.flatten(),8),ddof=0)
        corr = c[0,1]/np.sqrt(c[0,0]*c[1,1])
        self.assertAlmostEqual(result['model'],corr,places=12)
        self.assertAlmostEqual(corr,sum(result['split']),places=12)
        self.assertAlmostEqual(result['split'][0],np.cov((w@v[:,:,:2].mean(1)).T,ddof=0)[0,1]/
                               np.sqrt(c[0,0]*c[1,1]),places=12)
