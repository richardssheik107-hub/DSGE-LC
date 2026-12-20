import unittest
from copy import deepcopy
from itertools import product

import numpy as np

from scripts.lc_evidence import conditional_channels as ch
from scripts.lc_evidence.record import read


class ConditionalTests(unittest.TestCase):
    def setUp(self):
        self.eps = np.array(list(product([-1,1],repeat=4)))

    def test_kernel_and_bad_kernel(self):
        np.testing.assert_array_equal(ch.walsh(self.eps)@ch.walsh(self.eps).T,np.eye(16)*16)
        with self.assertRaises(ValueError):
            ch.walsh(np.ones((16,4)))

    def test_exact_contributions(self):
        u,v,w,g = self.eps.T
        x = (np.arange(2)[None,:,None]*2 + 2*u + 3*v + 5*u*v + g*w)
        y = (np.arange(2)[None,:,None]*4 + u - v - 2*u*v + 10*g*w)
        r = ch.parts(x,y,self.eps,1.)
        for label,val in dict(history=2.,demand=2.,material=-3.,interaction=0.,total=1.).items():
            self.assertAlmostEqual(r[label],val)
        self.assertAlmostEqual(r['by_mask'][2],-10.)
        self.assertAlmostEqual(r['by_mask'][11],10.)
        order = np.arange(15,-1,-1)
        self.assertEqual(r,ch.parts(x[:,:,order],y[:,:,order],self.eps[order],1.))

    def test_price_before_drivers(self):
        target = np.ones((2,5,16))
        x = target*np.arange(1,6)[None,:,None]
        v = x+target*self.eps[:,1]
        out = ch.parts(x,v,self.eps,2.)
        self.assertAlmostEqual(out['history'],1.)
        self.assertAlmostEqual(out['material'],0.)

    def test_exact_log_splits(self):
        one = np.ones((2,3,16))
        z = dict(previous=one,older=one,spot=one,prior=one,revised=one,
                 q=one,toll=one*.4,own=one*.6,capacity=one,active=one)
        old = dict(spot=one,q=one,toll=one*.2,own=one*.8,capacity=one,active=one)
        _,_,out = ch.quantities(z,old)
        np.testing.assert_allclose(out['toll'],.2)
        np.testing.assert_allclose(out['own'],-.2)
        z['own'] = one*.5
        with self.assertRaises(ValueError):
            ch.quantities(z,old)

    def test_entire_coverage(self):
        v = ch.validate(read(ch.OUT))
        self.assertEqual(sum(u['n'] for u in v['results'].values()),43008)
        alt = deepcopy(v)
        alt['results']['O114']['next'] = 0
        with self.assertRaises(ValueError):
            ch.validate(alt)
