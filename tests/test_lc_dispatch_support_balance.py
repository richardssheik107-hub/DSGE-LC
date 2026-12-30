import unittest

import numpy as np

from scripts.lc_evidence import dispatch_support_balance as s


class Balance(unittest.TestCase):
    @staticmethod
    def panel():
        i,c = .2,.4
        w,r = .09375*c,.25*c/.99
        stock,x = i+r+w,c-.01*w
        b = .75*c+r
        f = 1.-b-.01*i
        v = np.array([[1.,stock,stock,x,f,i,w,w,r,b,f]]*3)
        bands = np.array([[[.99,.99],[1.01,1.01]]]*3)
        return v,bands

    def test_accounting(self):
        v,_ = self.panel()
        h,k = s.volume_terms(v)
        D = np.array([[0.,1.,0.],[.1,.1,.2],[.1,.1,.3],[.2,.1,.25]])
        z = np.r_[np.ones(6),v[:,7],np.zeros(6),[.1,0.,0.],D.ravel()]
        np.testing.assert_allclose((h@z+k)[:5],[.99,.4,1.39,.3,.3])
        np.testing.assert_allclose((h@z+k)[5::2],[.4,.99**2+.099+.2,.25+.297+.2*.99**2])
        np.testing.assert_allclose((h@z+k)[6::2],v[:,3])

    def test_negative_dual_objective(self):
        a = np.ones((1,1))
        out = s.signed(a,np.array([1.]),np.array([-1.]),2.,np.array([1.]),np.array([-1.]))
        self.assertEqual(out,(-1.,-1.,0.))

    def test_original_with_scale(self):
        v,bands = self.panel()
        params = dict(k=.4,star=.41)
        buy = s.feb.buyer_ranges(v[None],np.array([[.7]]),np.ones((1,4)),np.zeros(3),params)[0]
        terms,hits,_,certs = s.solve_one(v,bands,buy)
        self.assertTrue(np.asarray(hits).all())
        self.assertLess(terms[:5,0].max(),s.EPS)
        price = np.r_[.7,np.ones(4),np.full(3,.99),np.full(3,1.01)]
        dz = s.adjustment(v,terms,price,params)
        self.assertTrue((dz[:,0]<=0.).all() and (dz[:,1]>=0.).all())
        rev = s.solve_one(v,bands,buy,certs)
        np.testing.assert_array_equal(terms,rev[0])

    def test_signed(self):
        s.verify(s.read(s.PUBLIC))
