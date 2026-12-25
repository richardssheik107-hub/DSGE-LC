import unittest
from copy import deepcopy
import numpy as np
from scripts.lc_evidence import live_pricing_bridge as b


class ForecastBridge(unittest.TestCase):
    def test_separate_updates(self):
        mu = np.array([[.02,.01,.03,-.04],[.01,-.01,-.02,.04]])
        k = np.array([[2.,-1.,1.],[.5,.8,-.1]])
        p = np.array([.04,-.01])
        f = b.predictions(mu,k,p,mu[:,0]+.03)
        np.testing.assert_allclose(f['quantity'][:,0],p+mu[:,1]+k[:,0]*.03)
        np.testing.assert_allclose(f['all'][:,1:],mu[:,2:]+k[:,1:]*.03,atol=1.e-15)
        np.testing.assert_allclose(f['stock'][:,0],p)
        np.testing.assert_equal(f['basis'][:,1],0.)

    def test_gap_and_no_perfect_price(self):
        x = np.arange(6.)*.01
        z = np.column_stack([1+x,1+x,2+x,3+x])
        g = b.predictions(z,.5*z[:,:3],x,x+.2)
        idx = np.array([1,2,3,5,6,7])
        r = b.assess(g,z,None,idx)['metrics']['all']
        self.assertNotIn('joint4',r)
        self.assertEqual(r['linked'][1],8)

    def test_previous_quotes(self):
        d = b.validate(b.read(b.OUT))
        self.assertEqual(len(d['cases']),14)
        for case in d['cases']:
            for label,x in case['panels'].items():
                self.assertEqual(x['excluded'],2 if label.endswith('settle') else 0)
                for group in b.P['windows']:
                    for method in b.METHODS:
                        l,r = [x['fits'][k][group]['metrics'][method] for k in ('same','next')]
                        if method in ('plain','plan','static'):
                            self.assertAlmostEqual(l['joint3'],r['joint3'])

    def test_no_comparator_switch(self):
        d = deepcopy(b.read(b.OUT))
        d['cases'][0]['panels']['spot_close']['fits']['same']['early']['metrics']['plain']['joint4'] += .01
        with self.assertRaises(ValueError):
            b.validate(d)
