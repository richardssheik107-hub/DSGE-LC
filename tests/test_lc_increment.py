"""Check the cross-window decomposition independently of any market files."""
import unittest

import numpy as np

from scripts.lc_evidence import increment as inc


class ExtraHistory(unittest.TestCase):
    def test_bridge(self):
        x = np.array([4.]*11+[-2.]*4)
        early,late = inc.decompose(x)
        self.assertEqual(abs(early).max(),0.)
        self.assertEqual(abs(late[:-1]).max(),0.)
        self.assertAlmostEqual(late[-1]**2,44./15.*36.)
        self.assertAlmostEqual(inc.ss(x),late[-1]**2)

    def test_cross_product_by_subtraction(self):
        p,q = np.random.default_rng(18423).normal(size=(2,150,15))
        a,n,s,x,r = inc.ledger(p,q)
        def direct(vals):
            return vals.var(axis=1)*15.-vals[:,:11].var(axis=1)*11.
        np.testing.assert_allclose(n,direct(p),atol=1.e-12)
        np.testing.assert_allclose(s,direct(q),atol=1.e-12)
        np.testing.assert_allclose(x,(direct(q+p)-direct(q-p))*.25,atol=1.e-12)
        np.testing.assert_allclose(r,direct(q-.25*p)+.08*a,atol=1.e-12)

    def test_time_varying_independent_variance(self):
        # The weighted sum follows by averaging every choice of signs, despite unequal amplitudes.
        rng = np.random.default_rng(775)
        y = rng.normal(size=(3,2,15))
        w = np.array([.1,2.,.5])
        eps = (np.array(list(np.ndindex(2,2,2)))*2.-1.)*w
        total = np.einsum('ib,blt->lit',eps,y)
        a = np.array(inc.ledger(*total)).mean(1)
        b = np.array(inc.ledger(y[:,0,:],y[:,1,:]))@w**2
        np.testing.assert_allclose(a,b,atol=1.e-12)

    def test_same_under_scale_and_location(self):
        p,q = np.random.default_rng(173).normal(size=(2,15))
        left,right = inc.detail(p,q),inc.detail(3*p-11.,3*q+24.)
        for k in left:
            self.assertAlmostEqual(left[k],right[k])

    def test_signed_result(self):
        data = inc.validate(inc.read(inc.OUT))
        for k,v in data['cases'].items():
            self.assertEqual(v['nonzero'],68*51,k)
        data['market']['calendar'][0]['ratio'] += .01
        with self.assertRaises(ValueError):
            inc.validate(data)


if __name__=='__main__':
    unittest.main()
