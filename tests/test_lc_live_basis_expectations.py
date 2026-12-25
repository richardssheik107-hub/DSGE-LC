import unittest
from copy import deepcopy

import numpy as np
from scripts.lc_evidence import live_basis_expectations as e


class Pricing(unittest.TestCase):
    def test_distinct_signs(self):
        v,level = e.components(np.ones(2),np.array([.75,1.25]),np.ones((2,8)))
        np.testing.assert_allclose(level,[.25,-.25])
        np.testing.assert_allclose(v[:,0],-v[:,3])
        np.testing.assert_allclose(v[:,2],0.)

    def test_jensen_first(self):
        p = np.array([[1.,3.]*4,[4.]*8])
        v,_ = e.components(np.ones(2),p.mean(1),p)
        self.assertAlmostEqual(v[0,2],np.log(2)-.5*np.log(3.))
        self.assertAlmostEqual(v[1,2],0.)
        self.assertLess(v[:,2].mean(),np.log(p.mean())-np.log(p).mean())

    def test_loss_preserves_month(self):
        r = np.random.default_rng(457)
        x = r.uniform(1.,2.,size=(10,8))
        v,_ = e.components(np.ones(10),x.mean(1)*.92,x)
        actual = r.normal(size=10)
        future = r.normal(size=10)
        future[-1] = np.nan
        card = e.loss(v,actual,future)
        self.assertAlmostEqual(card['basis'],np.linalg.norm(v[:,0]-actual)/np.linalg.norm(actual))
        self.assertAlmostEqual(card['mean_zero'],
           np.linalg.norm((v[:,1]-future)[:-1])/np.linalg.norm(future[:-1]))
        self.assertLessEqual(card['floor'],card['basis'])
        self.assertAlmostEqual(card['premium_cost'],card['basis']**2-card['expectations']**2)

    def test_release(self):
        r = deepcopy(e.validate(e.read(e.OUT)))
        self.assertEqual(sum(a['branches'] for a in r['cases']),2752512)
        r['cases'][0]['terminal'] = False
        with self.assertRaises(ValueError):
            e.validate(r)
