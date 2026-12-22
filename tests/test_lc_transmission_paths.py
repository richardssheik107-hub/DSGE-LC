"""Aggregation and design checks without private histories."""
import unittest
from itertools import product

import numpy as np

from scripts.lc_evidence import transmission_read as tr


class PairedNews(unittest.TestCase):
    def test_tapes(self):
        t = tr.tp.tapes()
        self.assertEqual(t.shape,(8,16,36))
        self.assertTrue(np.array_equal(t,tr.tp.tapes()))
        for b in t:
            np.testing.assert_array_equal(b[:,0],np.arange(16))
        self.assertEqual(len(np.unique(t[:,:,1:].reshape(128,-1),axis=0)),128)
        self.assertEqual(tr.POINTS,71952)

    def test_pair(self):
        s = np.array(list(product([-1.,1.],repeat=4)))
        rng = np.random.default_rng(11)
        x = rng.normal(size=(5,10,16,tr.L))
        y = tr.moments(x,s)
        for k in range(4):
            plus = x[:,:,s[:,k]==1].mean((1,2))
            minus = x[:,:,s[:,k]==-1].mean((1,2))
            np.testing.assert_allclose(y[:,k],.5*(plus-minus),atol=1.e-13)
        corrupt = s.copy()
        corrupt[-1] = corrupt[0]
        with self.assertRaises(ValueError):
            tr.moments(x,corrupt)

    def test_block_standard_error(self):
        x = np.zeros((tr.REP,tr.H+1,4,tr.L))
        x[:,2:,1,0] = np.arange(tr.REP)[:,None]
        mu,se = tr.combine(x)
        self.assertAlmostEqual(mu[3,1,0],3.5)
        self.assertAlmostEqual(se[3,1,0],np.sqrt(6/8))
        x[2,1,1,0] = 1.
        with self.assertRaises(ValueError):
            tr.combine(x)

    def test_information_and_activity_cases(self):
        for label in tr.tp.CASES:
            m = tr.model(label)
            self.assertEqual(m.ns,23 if label.startswith('active_') else
                             21 if label in ('common','buffer') else 22)
            self.assertEqual(m.eps.shape,(16,4))
            self.assertTrue(np.allclose(m.prob,1/16))
