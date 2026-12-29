import unittest

import numpy as np
from scripts.lc_evidence import dispatch_recipe_absorption as a


class BuyerAbsorptionTests(unittest.TestCase):
    def test_order(self):
        x = a.read(a.PUBLIC)
        a.verify(x)
        with self.assertRaises(ValueError):
            a.verify(dict(x,stamp='a'*64))

    def test_free_scales(self):
        r = np.random.default_rng(925)
        f1,f2,l1,l2,p1,p2,k,threshold = np.exp(r.standard_normal((8,4096)))
        p,h = np.log(p2/p1),(f2+l2)/(f1+l1)
        v = [q+k*np.maximum(f-threshold,0.) for q,f in ((p1,f1),(p2,f2))]
        z = a.ratio(v[1]/v[0],f2/f1,l2/l1)
        lo,hi = [a.free_units(p,h,l1,l2,threshold,s) for s in (True,False)]
        self.assertTrue(np.all((z>=lo-1.e-12)&(z<=hi+1.e-12)))
        out = a.reference(p,h,l1,l2,threshold,p1,f1,k,a.ratio(v[0],f1,l1))
        np.testing.assert_allclose(out,z,atol=1.e-12)

    def test_at_threshold(self):
        for low in (True,False):
            self.assertAlmostEqual(a.free_units(0.,1.,.2,.2,.13,low),0.)
        self.assertEqual(a.free_units(.1,1.,.2,.22,.13,True),-np.inf)
        self.assertEqual(a.free_units(.1,1.,.2,.18,.13,False),np.inf)
        self.assertGreater(a.free_units(.1,1.2,.2,.22,.13,True),0.)
        self.assertLess(a.free_units(-.1,.8,.2,.18,.13,False),0.)

    def test_fee_and_pickup(self):
        f = np.array([.2,.4,.6])
        k = np.array([1.,2.,3.])
        u = 1.1
        lo,mid,hi = [a.reference(.1,u,.07,.08+t,.4,1.,f,k,0.) for t in (.01,0.,-.01)]
        self.assertTrue(np.all((lo<mid)&(mid<hi)))
        self.assertEqual(a.reference(0.,1.,.01,.03,.03,1.,.01,.5,0.),-np.inf)

    def test_no_bridging(self):
        a1 = [[(-np.inf,-.3),(.3,np.inf)],[(-.1,.1)]]
        self.assertEqual(a.intersection(a1),[])
        self.assertEqual(a.intersection([[(1.,4.)],[(3.,5.)],[(3.,3.)]]),[(3.,3.)])
        self.assertEqual(a.group(a1)['possible'],1)
        self.assertAlmostEqual(a.group(a1)['min_radius'],.3)

    def test_threshold_reversal(self):
        # h strictly between the pickup and surcharge-transition boundaries.
        p=0.
        h=1.12
        self.assertEqual(a.free_units(p,h,.1,.12,.1,True),-np.inf)
        self.assertEqual(a.free_units(p,h,.1,.12,.1,False),np.inf)
