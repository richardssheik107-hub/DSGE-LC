import unittest

import numpy as np

from scripts.lc_evidence import dispatch_support_repricing as x


class RepricingTests(unittest.TestCase):
    def test_same_contracts(self):
        f = np.array([-.12,0.,0.,.02,-.09,-.08])
        s = np.array([.06,0.,0.,.01,.02,.08])
        entry = x.implied(f,s)
        np.testing.assert_allclose(entry,[-.01,.01],atol=x.E)
        low,high = x.price_ranges(f,s,entry)
        self.assertAlmostEqual(low,-.14)
        self.assertAlmostEqual(high,-.1)
        low,high = x.price_ranges(f,s,entry+np.array([.08,0.]))
        self.assertGreater(low,high)

    def test_distinct_information(self):
        z = np.array([[.015,.1,0.],[.035,.2,1.]])
        original = x.intersection(z,np.array([[.02,.03],[.04,.05]]),0.)
        self.assertEqual(original['resources_spot'],0)
        self.assertEqual(original['resources_quote'],2)
        self.assertEqual(original['quote_spot'],0)
        self.assertEqual(original['all'],0)

    def test_bound(self):
        par = dict(a0=1.5,k=.8,star=.1,H=1.,phi=.15,ab=1.8)
        levels = np.zeros((11,2))
        levels[5,1],levels[6,0] = .61,.35
        args = (.21,np.array([.8,.9]),levels,(.34,.2,.02),(1.2,-.1),par,
                np.array([[.4,.4],[.38,.38]]))
        a = x.update(*args,.99)
        b = x.update(*args,1.)
        self.assertGreater(a[0],b[0])
        self.assertGreaterEqual(a[1],b[1])

    def test_distinct_roots(self):
        edges = np.array([[-.1,.1]]*4+[[.2,.3]]*4)
        z = x.openings(edges.repeat(8,axis=0),[2048,2049,4095],0.)
        self.assertEqual([z['quoted'],z['physical'],z['both'],z['neither']],[4,2,0,2])

    def test_public(self):
        self.assertEqual(len(x.verify(x.read(x.PUBLIC))),5)
