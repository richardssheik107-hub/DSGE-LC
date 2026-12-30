"""Unit checks for the free allocation bound, independent of any private files."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_support_exchange as ex


class Exchange(unittest.TestCase):
    def test_common_marginal_product(self):
        d,x = ex.allocation(2.,1.)
        self.assertAlmostEqual(.15/d,.10/x)
        self.assertAlmostEqual(d,1.2)
        self.assertAlmostEqual(x,.8)

    def test_monotone_use(self):
        d,x = ex.allocation(1.,1.2)
        self.assertGreater(d,.6)
        self.assertAlmostEqual(d+x,1.)
        with self.assertRaises(ValueError):
            ex.allocation(1.,0.)

    def test_seller_and_buyer_sources(self):
        row = [1.,.376,.4,.4,.62,.2,.02,.03,.12,.352,.6]
        pair,total,err = ex.flows(row,np.array([[.96,.35],[1.05,.4]]),(.2,.17),.99)
        self.assertAlmostEqual(total,1.05+.99*.4-.14+.99*.2-.17)
        self.assertAlmostEqual(pair[0],.896)
        self.assertLess(err,ex.E)

    def test_trial_bound_is_conservative(self):
        def score(r):
            return r-np.array([.8,1.1,1.4])
        values,roots = ex.critical(score,[1.,1.3,1.5])
        self.assertIsNone(roots[0])
        self.assertTrue(1.<roots[1]<1.1 and 1.1<roots[2]<1.4)
        self.assertGreater(values[0],0.)

    def test_mixed_result_no_global_rejection(self):
        r = ex.summarize([dict(equality=[0.]*3,required=[None]*3),
                          dict(equality=[-.1]*3,required=[1.1]*3)])
        self.assertIsNone(r[0]['minimum'])
        self.assertEqual(r[0]['rejected'],1)

    def test_joint_envelope(self):
        node = [.36,.2,.01,1.,1.]
        par = dict(k=.1,star=.5,ab=1.2,H=1.,phi=.15,a0=1.5)
        def outcome(T,r):
            return ex.margins(T,.6,.01,node,par,np.array([.9,1.]),r)[0]
        before = outcome(.9,1.)
        self.assertTrue(np.all(outcome(1.,1.)>before))
        self.assertTrue(np.all(outcome(.9,1.1)>before))

    def test_public(self):
        self.assertEqual(len(ex.verify(ex.read(ex.PUBLIC))),4)
