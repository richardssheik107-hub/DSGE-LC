import unittest
from copy import deepcopy
from itertools import product

import numpy as np

from scripts.lc_evidence import live_roll_report as a

r = a.run


class Rolling(unittest.TestCase):
    def test_convolution(self):
        n = 5
        y = np.arange(10).reshape(n,2)/8.
        sig,sd = np.array([.5,.25]),np.array([.8,.7])
        d,p,q = r.weights(y,sig,sd)
        np.testing.assert_array_equal(d,np.array(list(product([-1,1],repeat=n))))
        z = np.stack([np.convolve(x*sig[0],[.25,.5,.25],mode='valid') for x in d])
        pp = np.exp(-.5*(((z-y[2:,0])/sd[0])**2).sum(1))
        np.testing.assert_allclose(pp/pp.sum(),p)
        np.testing.assert_allclose(q[:,1]/q[:,0],np.exp(2*y[:,1]*sig[1]/sd[1]**2))
        y[:2,0] = 777
        np.testing.assert_allclose(r.weights(y,sig,sd)[1],p)

    def test_unmeasured_investment_and_neutral_measure(self):
        draws,info = r.draw(np.zeros((5,2)),np.array([.25,.35]),np.ones(2))
        self.assertEqual(info['cost_modes'],5)
        for j in range(r.P['draws']):
            b = np.array(draws['both'][j])
            u = np.array(draws['prior'][j])
            np.testing.assert_array_equal(u%4,b%4)
            np.testing.assert_array_equal(7-u,draws['prior'][j^1])
        np.testing.assert_array_equal(np.array(draws['modal'][0])^1,draws['modal'][1])

    def test_subtree(self):
        v = [np.arange(8**j).reshape(-1,1) for j in range(4)]
        for j in range(8):
            z = r.child(v,j)
            self.assertEqual([len(b) for b in z],[1,8,64])
            self.assertEqual(z[2][-1,0],64*(j+1)-1)

    def test_repricing(self):
        m = [[1.,10.,2.,5.,0.],[2.,10.,3.,3.,.02]]
        np.testing.assert_allclose(a.flow(m)[0],
            [np.log(2.),0.,np.log(1.5),np.log(1.5),.3,.002])

    def test_no_silent_drops(self):
        doc = a.validate(a.read(a.OUT))
        o = deepcopy(doc)
        o['cases'][0]['checkpoints'].pop(0)
        with self.assertRaises(ValueError):
            a.validate(o)
        p = deepcopy(doc)
        p['cases'][0]['scenarios'][0]['records'][0]['steps'] = -2
        with self.assertRaises(ValueError):
            a.validate(p)
