"""Conditional flow bounds must not be read as independent delivery data."""
from copy import deepcopy
from itertools import product
import unittest
import numpy as np

from scripts.lc_evidence import dispatch_common_gate as g


class FlowReversal(unittest.TestCase):
    def test_zero_rounding_exactly_reconciles_both_balances(self):
        p = np.zeros((2,2,2,2))
        p[0,:,:,0] = [[10.,9.],[3.,2.6]]
        p[1,:,:,0] = [[9.,12.],[2.6,3.1]]
        ratios = p[:,:,1,0]/p[:,:,0,0]
        expected = (12.+.99*2.6-3.1)/(9.+.99*3.-2.6)
        np.testing.assert_allclose(g.direct(p),[expected]*2)
        np.testing.assert_allclose(g.calendar([.3,.3],np.repeat(ratios[:,None],2,axis=1)),[expected]*2)

    def test_fractional_corners_cover_midpoints(self):
        b = np.array([[[.8,.7],[.9,.9]],[[1.2,1.15],[1.3,1.25]]])
        lo,hi = g.calendar([.2,.3],b)
        for r,u,t,q,h in product(*[np.linspace(i,j,3) for i,j in
                    [(.2,.3),(.8,.9),(.7,.9),(1.2,1.3),(1.15,1.25)]]):
            v = (u*q+(.99-h)*r*t)/(u+(.99-t)*r)
            self.assertTrue(lo-1.e-12<=v<=hi+1.e-12)
        with self.assertRaises(ValueError):
            g.calendar([5.,6.],np.array([[[.8,2.],[.9,3.]],[[1.,1.],[1.,1.]]]))

    def test_conditional_cut_changes_to_added_dispatch(self):
        a = np.ones(3)
        r = g.shifts(a,.25*a,a,.24*a,1.0075*a,.6*a,.55*a,.97*a,[1.28,1.21])
        self.assertGreater(r['fixed_q_required_cut'][0],0.)
        self.assertGreater(r['both_min_add'][0],0.)
        self.assertAlmostEqual(r['both_min_add'][0],1.28*np.exp(-.01)+.99*.25-.25*1.21*np.exp(.01)-1.0075)

    def test_rejected_revisions(self):
        doc = g.read(g.PUBLIC)
        self.assertTrue(g.verify(doc))
        for k in ('cap_dual','Q_up','sibling_Q_up','installed_fits'):
            x = deepcopy(doc)
            x['arms']['common'][k] = 37
            with self.assertRaises(ValueError):
                g.verify(x)
        x = deepcopy(doc)
        x['arms']['pool']['rising']['both_min_add'][0] = -.1
        with self.assertRaises(ValueError):
            g.verify(x)


if __name__=='__main__':
    unittest.main()
