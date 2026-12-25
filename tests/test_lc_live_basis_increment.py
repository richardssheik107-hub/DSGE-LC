import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import live_basis_increment as b


class Increment(unittest.TestCase):
    def test_constant_and_change(self):
        target = np.arange(1.,8.)
        methods = b.alternatives(target,2*target,target/2.)
        part = b.components(target,methods)
        self.assertAlmostEqual(part['total'],0.)
        self.assertAlmostEqual(part['level'],-1.)
        self.assertAlmostEqual(part['change'],-1.)
        self.assertAlmostEqual(part['cross'],2.)
        self.assertAlmostEqual(part['prior_alignment'],0.)
        self.assertAlmostEqual(part['mean_term']+part['within'],part['total'])
        self.assertAlmostEqual(part['size'],1.)

    def test_no_price_advantage_by_construction(self):
        # Correct basis alone need not improve the implied second quotation.
        p = np.arange(1.,8.)
        basis = p/8.
        y = np.column_stack([p/9.,p/5.,p,p/3.,p/7.,basis])
        methods = b.alternatives(.8*basis,basis,p/2.)
        results,_,_ = b.score(y,p+1.5*basis,p/3.,p/7.,methods,np.arange(1,8))
        np.testing.assert_allclose(results['kernel']['basis'],0.)
        np.testing.assert_allclose(results['kernel']['next_price'],3.)

    def test_drop_both_ends(self):
        r = np.random.default_rng(456)
        calendar = np.array([2,3,5,6,7,9,10,11])
        y = r.normal(size=(len(calendar),8))
        z = r.normal(size=(6,len(calendar)))
        scores,_,drops = b.score(y,*z[:3],b.alternatives(*z[3:]),calendar)
        self.assertEqual(drops,[-1,*range(1,12)])
        for i,d in enumerate(drops):
            keep = [j for j,k in enumerate(calendar) if d not in [k-1,k]]
            pred = np.column_stack([*z[:3],z[4]])[keep]
            target = y[keep,2:6]
            rmse = np.linalg.norm((pred-target)/np.linalg.norm(target,axis=0))/2.
            self.assertAlmostEqual(scores['kernel']['joint'][i],rmse)

    def test_release(self):
        d = deepcopy(b.validate(b.read(b.OUT)))
        d['panels']['spot_close']['early']['terms']['change']['range'][0] += .01
        with self.assertRaises(ValueError):
            b.validate(d)
