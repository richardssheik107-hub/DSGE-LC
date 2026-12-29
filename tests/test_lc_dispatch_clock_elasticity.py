"""Conditional receipts, signed simplex and independent endpoint tests."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import dispatch_clock_elasticity as a


def example():
    # First flexible bounds, first L and P, second U and L ranges,
    # second P range, marginal fee, cutoff, wage and demand-side change.
    return np.array([[.8,.8,.4,1.5,1.4,1.7,.2,.8,1.2,1.6,.6,1.,.08,.11]])


class ConditionalElasticity(unittest.TestCase):
    def test_independent_stationary_solver_and_same_realizable_receipt(self):
        data = example()
        axis = np.linspace(.2,.8,50001)
        for p in ((-.7,-.14,-.49),(-.6,-.2,-.1),(-.9,-.04,-.67),(-.7,-.3,0.)):
            lo,hi,hit = a.interval(data,p)
            other = a.interval(data,p,'bracket')
            assert_allclose([lo,hi,hit],other,atol=1.e-10,rtol=0.)
            e,s,c = p
            D = 1.+.15*e+s+c
            first = D*np.log(1.5)+(D-s)*np.log(.8)-c*np.log(.4)+D*.08+.11

            def level(U,P):
                f = U-axis
                return D*np.log(P+.6*np.maximum(f-1.,0.))+(D-s)*np.log(f)-c*np.log(axis)-first

            self.assertLessEqual(lo[0],level(1.4,1.2).min()+1.e-10)
            self.assertGreaterEqual(hit[0],level(1.7,1.6).max()-1.e-10)

    def test_positive_e_monotonic_receipt_and_original_elasticity(self):
        data = example()
        p = (.5,.075,.05)
        ans = a.interval(data,p)
        D = 1.2
        first = D*np.log(1.5)+1.125*np.log(.8)-.05*np.log(.4)+D*.08+.11
        want = [D*np.log(P+.6*max(U-L-1.,0.))+1.125*np.log(U-L)-.05*np.log(L)-first
                for U,L,P in [(1.4,.8,1.2),(1.7,.2,1.6)]]
        assert_allclose([ans[0][0],ans[1][0]],want,atol=1.e-13,rtol=0.)
        self.assertAlmostEqual(D/(D-.075),16./15.)

    def test_share_floor_restricts_negative_epsilon_in_the_right_direction(self):
        for h in a.FLOORS:
            v = a.cells(-1,h)[0]
            self.assertGreaterEqual(np.min(v[1:,1]/v[1:,0]),h-1.e-15)
            self.assertAlmostEqual(v[1:,1].max(),-h)
        self.assertAlmostEqual(a.necessary_share(.25,2.,np.array([3.]),np.array([2.]))[0],.3)

    def test_positive_e_clipping_preserves_only_weak_slopes(self):
        for v in a.cells(1,weak=True):
            e,s,c = v.T
            self.assertTrue(np.all(16.*s <= 1.+.15*e+s+c+a.EPS))

    def test_two_methods_confirm_cell_rejection_and_an_interior_witness(self):
        d = example()
        p = np.array([-.3,-.10,-.06])
        found = a.witness({'d':(d,np.array([0]))},p,.28)
        self.assertIsNotNone(found)
        d[0,-1] += 20.
        got = a.search({'d':(d,np.array([0]))},a.cells(-1,.28),.28)
        self.assertEqual((got['result'],got['nodes'],got['cuts']),('excluded',1,1))


if __name__=='__main__':
    unittest.main()
