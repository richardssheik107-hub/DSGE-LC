import unittest
from copy import deepcopy

import numpy as np
from scripts.lc_evidence import live_dated_children as a


class ArrivalResponse(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(452)
        self.x = rng.normal(size=(5,8,4))
        self.w = np.arange(1.,6.)/15.

    def test_conditional_weights(self):
        for tag in ('kernel','parent_fixed','model_noise'):
            result,ess = a.conditional(self.x,self.w,.3,.8,tag)
            q = self.w[:,None]*np.exp(-((self.x[:,:,0]-.3)/.8)**2/2)
            if tag=='parent_fixed':
                q = (q/q.sum(1)[:,None])*self.w[:,None]
            q = q/q.sum()
            np.testing.assert_allclose(result,q.reshape(-1)@self.x.reshape(-1,4))
            self.assertAlmostEqual(ess,1./np.sum(q*q))

    def test_no_look_ahead(self):
        y = self.x.copy()
        y[:,:,2] += 2.
        out = [a.conditional(x,self.w,.01,.5,'kernel')[0] for x in [self.x,y]]
        np.testing.assert_allclose(out[1]-out[0],[0.,0.,2.,0.],atol=1.e-14)

    def test_no_price_signal(self):
        for tag in ('sign','prior'):
            r,_ = a.conditional(self.x,self.w,0.,.5,tag)
            np.testing.assert_allclose(r,self.w@self.x.mean(1))
        with self.assertRaises(ValueError):
            a.conditional(abs(self.x),self.w,-1.,.5,'sign')

    def test_aggregate(self):
        d = deepcopy(a.validate(a.read(a.OUT)))
        self.assertEqual(len(d['cases']),14)
        for x in d['calendar'].values():
            self.assertEqual(x['used'],[[21,21],[14,14],[20,20],[19,19]])
        w = d['cases'][0]['panels']['spot_close']['same']['windows']['early']
        w['plain']['joint4'] += .01
        with self.assertRaises(ValueError):
            a.validate(d)
