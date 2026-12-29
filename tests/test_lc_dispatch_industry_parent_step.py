"""Synthetic local parent and child derivatives, without tree solves."""
import unittest
import numpy as np
from scripts.lc_evidence import dispatch_industry_parent_step as d


class ParentStep(unittest.TestCase):
    def test_response(self):
        J = np.array([[4.,1.,2.],[3.,6.,0.],[1.,0.,5.]])
        r = np.array([1.,2.,-1.])
        S,step,f,miss,impact = d.schur(J,r,1,2)
        self.assertAlmostEqual(S[0,0],4.-3./6.-2./5.)
        np.testing.assert_allclose(J@step,-r,atol=1.e-14)
        np.testing.assert_allclose(f,[-.25])
        np.testing.assert_allclose(miss,[1.25,-1.25])
        self.assertAlmostEqual(impact[0],-1.25/6.+2.*1.25/5.)

    def test_no_sibling_coupling(self):
        J = np.eye(6)
        J[4,2] = 1.e-9
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            d.schur(J,np.zeros(6),2,2)

    def test_splice(self):
        y = np.ones((8,27))
        h = np.array([-.15,.15,0.])
        change = d.splice(y,h,-.02,-.01)
        np.testing.assert_allclose(change[:,12],.003)
        np.testing.assert_allclose(change[:,13],-.003)
        np.testing.assert_allclose(change[:,16:18],np.tile([-.02,-.01],(8,1)))
        self.assertEqual(np.count_nonzero(change),32)
        np.testing.assert_array_equal(y,np.ones_like(y))

    def test_nonzero_financier(self):
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            d.splice(np.ones((8,27)),np.array([-.15,.10,.05]),-.01,-.01)

    def test_complex_state(self):
        class T:
            def allocation(self,x,v):
                return v
            def move(self,x,z):
                out = np.zeros((1,8,27),dtype=x.dtype)
                out[:,:,17] = z[:,16]
                return out
        v = np.zeros((1,32),complex)
        v[0,16] = 3j*d.EPS
        a = d.advance(T(),np.ones((1,27)),v)
        np.testing.assert_allclose(a[:,17].imag/d.EPS,3.)

    def test_index(self):
        a = np.zeros((64,32))
        a[27,23] = -1.
        self.assertEqual(d.address(a),[27,23])


if __name__=='__main__':
    unittest.main()
