import unittest

import numpy as np

from scripts.lc_evidence import dispatch_recipe_identity as audit


class Identity(unittest.TestCase):
    def setUp(self):
        self.p = dict(epsilon=1.5,n=.6,s=.15,k=.5,star=1.,ab=2.,a0=1.4,H=1.,phi=.15,omega=.4)
        f,L,P,z,w = np.array([[.8,1.,1.3],[.9,1.2,.95],[2.,1.8,1.6],[-.1,.3,.2],[1.,1.5,1.2]])
        pi = P+.5*np.maximum(0.,f-1.)
        sales = pi*f/.15
        N = .6*sales/w
        y = 2.*N**.6*f**.15*L**.1
        Y0 = y*(sales/y/(w/1.4))**1.5*1.5*np.exp(-z)
        self.x = np.column_stack([f,L,P,pi,z,w,Y0])[[[0,1],[1,2]]]

    def test_both_faces(self):
        Z,e,d = audit.identity(self.x,self.p)
        self.assertEqual(Z.shape,(2,2))
        self.assertLess(max(abs(e).max(),abs(d).max()),1.e-13)

    def test_equal_level_shift(self):
        self.x[:,:,4] += .3
        _,e,d = audit.identity(self.x,self.p)
        np.testing.assert_allclose(e,.3)
        self.assertLess(abs(d).max(),1.e-13)

    def test_one_date_error(self):
        self.x[1,1,6] *= 2.
        _,_,d = audit.identity(self.x,self.p)
        np.testing.assert_allclose(d,[0.,np.log(2.)],atol=1.e-13)

    def test_price_is_not_marginal(self):
        self.x[:,:,3] = self.x[:,:,2]
        with self.assertRaises(AssertionError):
            audit.identity(self.x,self.p)

    def test_invalid_levels(self):
        for col in (0,1,2,3,5,6):
            x = self.x.copy()
            x[0,0,col] = 0.
            with self.assertRaises(ValueError):
                audit.identity(x,self.p)


if __name__=='__main__':
    unittest.main()

