"""Checks for #960."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_bridge_signals as m


class Contrasts(unittest.TestCase):
    def test_coordinates(self):
        v = m.basis()
        a = m.transform(v[None])
        np.testing.assert_array_equal(a[0,:,1:],np.eye(7))

    def test_constant(self):
        self.assertTrue(np.all(m.transform(np.ones((12,8,3)))==0))

    def test_cross(self):
        u,v,w = m.basis()[:,1:4].T
        y = 2+u*v-2*w
        coefs = m.transform(y[None,:,None])
        np.testing.assert_array_equal(coefs[0,:,0],[0,0,-2,1,0,0,0])

    def test_weights(self):
        z = np.zeros((1,8,len(m.NAMES)))
        z[0,:,0] = m.basis()[:,1]
        a = m.table([z,3*z.repeat(8,axis=0)])
        self.assertAlmostEqual(a['effects']['demand']['contrast'][0],2)
        self.assertAlmostEqual(a['effects']['all']['rms'][0],np.sqrt(5))

    def test_missing(self):
        with self.assertRaises(ValueError):
            m.transform(np.ones((1,7,2)))

    def test_proof(self):
        self.assertTrue(m.verify(m.read(m.PUBLIC)))
