import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import live_joint_quotes as j


class TwoQuotes(unittest.TestCase):
    def test_both_quotes(self):
        rng = np.random.default_rng(464)
        raw = rng.normal(size=(5,8,4))
        w = rng.dirichlet(np.ones(5))
        h = np.array([[2.,.2],[.2,.1]])
        s = np.array([.2,.4])
        for method in ['diagonal','joint']:
            sigma = h if method=='joint' else np.diag(np.diag(h))
            pred,ess,d,zero = j.conditioned(raw,w,s,h,method)
            y = raw[:,:,[0,3]]-s
            z = np.einsum('hij,jk,hik->hi',y,np.linalg.inv(sigma),y)
            weights = w[:,None]*np.exp(-z/2.)
            weights /= weights.sum()
            np.testing.assert_allclose(pred,(weights[:,:,None]*raw).sum((0,1)))
            self.assertAlmostEqual(ess,1./(weights**2).sum())
            self.assertAlmostEqual(d,z.min())
            self.assertEqual(zero,0)

    def test_constant_spread_likelihood(self):
        rng = np.random.default_rng(100)
        raw = rng.normal(size=(3,8,4))
        raw[:,:,3] = 0.
        w = np.full(3,1./3)
        same,_ = j.c.conditional(raw,w,.2,.5,'kernel')
        both = j.conditioned(raw,w,[.2,.7],np.diag([.25,.04]),'joint')
        np.testing.assert_allclose(same,both[0])

    def test_disclosure(self):
        r = deepcopy(j.validate(j.read(j.OUT)))
        r['cases']['spot_close']['coverage']['joint']['n'] -= 1
        with self.assertRaises(ValueError):
            j.validate(r)
