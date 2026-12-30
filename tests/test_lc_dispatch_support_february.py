import unittest

import numpy as np

from scripts.lc_evidence import dispatch_support_february as s


class February(unittest.TestCase):
    @staticmethod
    def levels():
        i,c = .2,.4
        w,reserve = .09375*c,.25*c/.99
        stock,x = i+reserve+w,c-.01*w
        batch = .75*c+reserve
        f = 1.-batch-.01*i
        v = np.array([[1.,stock,stock,x,f,i,w,w,reserve,batch,f]]*3)
        b = np.array([[[.99,.99],[1.01,1.01]]]*3)
        return v,b

    def test_all_relaxations(self):
        v,b = self.levels()
        g = s.buyer_ranges(v[None],np.array([[.69]]),np.ones((1,4)),
                           np.zeros(3),dict(k=.3,star=.405))
        for option in s.CASES[2:]:
            proof = s.conditional(v,b,g[0],option)
            self.assertTrue(s.audit(v,b,g[0],option,proof)[0])

    def test_price_kink_nonunit(self):
        v,b = self.levels()
        f = v[0,4]
        q0 = np.array([[.7]])
        star = .7*f
        rates = s.buyer_ranges(v[None],q0,np.ones((1,4)),np.zeros(3),dict(k=.9,star=star))
        self.assertLess(rates[0,0,0,0],f)
        self.assertGreater(rates[0,0,1,0],f)
        self.assertAlmostEqual(rates[0,0,0,0],f*np.exp(-.01))
        self.assertLess(rates[0,0,1,0],f*np.exp(.01))

    def test_february_is_scored(self):
        v,b = self.levels()
        b[0,:,0] = [1.03,1.12]
        proof = s.conditional(v,b,None,'same_feb_output')
        self.assertFalse(s.audit(v,b,None,'same_feb_output',proof)[0])

    def test_keep_units(self):
        v,_ = self.levels()
        v[0,0] = 2.
        np.testing.assert_array_equal(s.suffix(v[None])[0],v[1:]/2)

    def test_release(self):
        s.verify(s.read(s.PUBLIC))
