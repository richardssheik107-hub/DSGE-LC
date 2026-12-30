"""#963. Independent synthetic paths, no optimizer or data archive required."""
from unittest import TestCase, main
import numpy as np
from scripts.lc_evidence import dispatch_timing_gate as g


class TimingGate(TestCase):
    def test_cohorts_survive_once(self):
        x,y = np.zeros((2,4,27))
        x[:,5],x[:,19],x[:,18] = 4.,5.,3.
        y[:,5],y[:,19],y[:,18],y[:,4] = 8.,7.,2.,20.
        a = g.amounts(x,y)
        np.testing.assert_allclose(a['pick'],5.-.09375*4+.99*.09375*8)
        np.testing.assert_allclose(a['stock'],2.+.25*7/.99+.09375*4)
        np.testing.assert_allclose(a['gate'],20.+.99*a['previous']-a['stock'])
        d = g.amounts(-x,-y)
        for k in a:
            np.testing.assert_allclose(d[k],-a[k])
        y[0,19] += .01
        with self.assertRaises(ValueError):
            g.amounts(x,y)

    def test_moving_denominator_can_reverse_sign(self):
        a = dict.fromkeys((*g.FLOW,'stock','previous','q_previous','order'),np.ones(1))
        d = dict.fromkeys(a,0.)
        d.update(stock=-.01,previous=-.02,gate=.02,q_previous=.05)
        z = g.log_effects(a,d)[0]
        np.testing.assert_allclose(z,[-.05,.01,-.03,-.05,-.05,0.])

    def test_timing(self):
        x = [np.zeros((8**i,27)) for i in range(5)]
        d = [np.zeros_like(a) for a in x]
        x[1][:,0] = g.SIGN
        for i,c in enumerate((-1.,.2,.16,.128),1):
            d[i][:,0] = c*np.repeat(g.SIGN,8**(i-1))
            if i>1:
                d[i][:,23] = d[i][:,0]
        g.signal(x,d)
        d[3][5,0] += 1.
        with self.assertRaises(ValueError):
            g.signal(x,d)

    def test_first_sign_and_immediate_siblings_are_distinct(self):
        y = np.zeros((8,64,len(g.COLUMNS)))
        pulse = np.repeat(g.SIGN,8)
        new = np.tile(g.SIGN,8)
        y[:,:,1],y[:,:,2],y[:,:,3] = pulse+2*new,2*new,pulse
        y[:,:,4] = pulse+np.arange(8)[:,None]
        z = g.split(y)
        self.assertEqual(z['contrast']['pick'],1.)
        self.assertEqual(z['siblings']['pick'],0.)
        self.assertEqual(z['siblings']['gate'],2.)
        self.assertEqual(z['other_parents']['pick'],1.)
        self.assertEqual(z['mean']['stock'],3.5)
        self.assertEqual(z['positive_stock'],256)
        y[0,1,3] += .1
        with self.assertRaises(ValueError):
            g.split(y)

    def test_incomplete_or_mixed_parents(self):
        with self.assertRaises(ValueError):
            g.split(np.zeros((7,8,len(g.COLUMNS))))
        x = np.zeros((8,27))
        x[4,18] = 2.
        with self.assertRaises(ValueError):
            g.following(x)


if __name__=='__main__':
    main()
