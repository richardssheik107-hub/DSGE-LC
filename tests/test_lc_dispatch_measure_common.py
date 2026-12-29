"""Synthetic bounds and portable receipts only. No private survey values."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_measure_common as measure


def exact(*values):
    return np.array([values, values],float)


class CommonMeasurement(unittest.TestCase):
    def test_proportional_units(self):
        s = exact(2,4,6)
        for f in (measure.production,measure.cross_products):
            self.assertEqual(f(s,s*12),0.)
            self.assertAlmostEqual(f(s,exact(2,4,24)),1/3)
            self.assertAlmostEqual(f(exact(2,4,24),s),1/3)

    def test_one_prior_for_both_months(self):
        # Either month would fit separately by changing the prior multiplier.
        s = np.array([[1.,1.,2.],[2.,1.,2.]])
        t = exact(1,1,1)
        self.assertGreater(measure.production(s,t),0.)
        self.assertAlmostEqual(measure.production(s,t),measure.cross_products(s,t))

    def test_touching_printed_boxes(self):
        s = np.array([[1.,2.,3.],[2.,3.,4.]])
        t = exact(2,2,4)
        self.assertEqual(measure.production(s,t),0.)
        self.assertEqual(measure.cross_products(s,t),0.)

    def test_one_middle_endpoint(self):
        # Each adjacent difference can vanish. Both cannot vanish together.
        s = np.array([[10.,10.,50.],[10.,50.,50.]])
        t = exact(10,10,10)
        q = exact(500,100,100)
        for f in (measure.inventory,measure.forward):
            self.assertAlmostEqual(f(s,t,q),.1)
            self.assertAlmostEqual(f(t,s,q),.1)

    def test_common_increments_not_common_levels(self):
        s = exact(10,13,17)
        for f in (measure.inventory,measure.forward):
            self.assertAlmostEqual(f(s,s+30,exact(1,2,3)),0.)
            self.assertAlmostEqual(f(s,exact(10,11,15),exact(80,100,20)),.01)

    def test_numerical_agreement(self):
        rng = np.random.default_rng(794)
        for _ in range(20):
            s,t,q = [np.sort(rng.uniform(1.,9.,(2,3)),axis=0) for _ in range(3)]
            self.assertAlmostEqual(measure.production(s,t),measure.cross_products(s,t))
            self.assertAlmostEqual(measure.inventory(s,t,q),measure.forward(s,t,q))

    def test_same_steel_scale_in_both_stock_series(self):
        def cell(u,v):
            center = np.array([u,2*u,v,v+1,3*u,v+2])/u
            return np.stack([center,center-.5/u,center+.5/u])
        cells = dict(SS=cell(10,9),ST=cell(10,13),TS=cell(25,9),TT=cell(25,13))
        _,_,s,t = measure.bridge(cells)
        np.testing.assert_allclose(t-s,.4)
        cells['ST'][:,5] += .1
        with self.assertRaises(ValueError):
            measure.bridge(cells)

    def test_invalid_width(self):
        with self.assertRaises(ValueError):
            measure.production(np.array([[2,1,3],[1,1,3]]),exact(1,1,1))

    def test_portable(self):
        body = measure.read(measure.PUBLIC)
        self.assertEqual(measure.verify(body),body['fingerprint'])
        body['groups']['main']['excess']['pct'][0] += .1
        body['fingerprint'] = measure.canonical({k:v for k,v in body.items() if k!='fingerprint'})
        with self.assertRaises(ValueError):
            measure.verify(body)


if __name__=='__main__':
    unittest.main()
