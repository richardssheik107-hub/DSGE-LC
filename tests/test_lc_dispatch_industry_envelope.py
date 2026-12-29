import unittest
import numpy as np

from scripts.lc_evidence import dispatch_industry_envelope as s


class Envelopes(unittest.TestCase):
    def test_ends(self):
        lo = np.array([[0.,.01,.07]])
        hi = np.array([[.01,.07,.09]])
        v = s.costs(lo,hi)
        self.assertAlmostEqual(v['roll'][0],.03)
        self.assertAlmostEqual(v['free'][0],.015)

    def test_nesting(self):
        rng = np.random.default_rng(869)
        p = rng.uniform(-.1,.2,(64,3))
        b = rng.uniform(-.01,.01,p.shape)
        base = s.prior.bounds(p,b)
        z = p.cumsum(1)+b
        for k in ('fixed','free'):
            r = s.costs(z,z)[k]
            np.testing.assert_allclose(r,base[k])
            wide = s.costs(z-.002,z+.002)[k]
            self.assertTrue((wide<=r).all())

    def test_sign_before_closeness(self):
        x = dict(spot=np.ones((2,1)),lower=np.exp([[.001],[-.001]]),
                 upper=np.exp([[.002],[.001]]),last=False)
        _,flags = s.test_window(x,np.array([[0.,0.,0.,-.002]]),np.zeros((2,1,4)),'ratio')
        self.assertEqual(flags['close'].tolist(),[False,True])
        self.assertTrue(flags['band'].all())

    def test_bad_interval(self):
        with self.assertRaises(Exception):
            s.costs(np.ones((1,1)),np.zeros((1,1)))
