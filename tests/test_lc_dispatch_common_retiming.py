"""Reproducible projections without uploading observed levels or solved histories."""
from copy import deepcopy
import unittest
import numpy as np
from scripts.lc_evidence import dispatch_common_retiming as m

class TestRetiming(unittest.TestCase):
    def test_shared_level(self):
        x = np.ones(3)
        r = np.array([0.,.1,0.])
        single = m.logbox(x,r,'same')
        outer = m.logbox(x,r,'wide')
        self.assertLess(single[1,2],outer[1,2])
        self.assertGreater(single[0,2],outer[0,2])
        self.assertAlmostEqual(single[1,2],np.exp(.02))
        with self.assertRaises((ValueError,AssertionError,RuntimeError)):
            m.logbox(x,x,'same')

    def test_paired_histories(self):
        p = m.logbox(np.ones(3),np.zeros(3),'same')
        rows = np.array([[[1.,.2,.2,.2,.798],[1.,.2,.2,.2,.798]],
                         [[1.,.2,.2,.2,.798],[1.,.185,.2,.2,.813]]])
        result = m.project(rows,p,p,np.array([[0.,-.05],[0.,.05]]),np.array([0.,.1]),
                           np.array([[.6,.4,0.]]*2),(.15,.10,.6))
        self.assertEqual(result['both_marginal'],2)
        self.assertEqual(result['both'],1)
        self.assertEqual(result['up']['both'],0)
        self.assertGreater(result['up']['gap'],0.)
        self.assertAlmostEqual(result['price_need']['march'],.14)
        rows[1,1,2] = .201
        with self.assertRaises((ValueError,AssertionError,RuntimeError)):
            m.project(rows,p,p,np.array([[0.,-.05],[0.,.05]]),np.array([0.,.1]),
                           np.array([[.6,.4,0.]]*2),(.15,.10,.6))

    def test_dedicated(self):
        tech = .15,.10,.6
        s = m.use_bound(np.array([.9]),np.array([.4]),np.array([[.6,.4]]),
                        np.array([[0.,.11]]),tech,False)
        self.assertEqual(s['original'],0)
        self.assertEqual(s['combined'],1)
        self.assertEqual(s['dedicated_product'],0)
        self.assertEqual(s['pool_product'],1)
        self.assertAlmostEqual(s['gap'][0],.1)

    def test_no_unpaired_success(self):
        u = m.joint_use(np.array([.8,.6]),np.array([[.6,.4,.1],[.6,.4,.2]]),(.15,.10,.6))
        self.assertEqual(u['feasible'],0)
        self.assertAlmostEqual(u['missing'][0],.101)
        self.assertGreater(u['labor'][0],0.)

    def test_paid_once(self):
        t = m.use_bound(np.array([.901]),np.array([.4]),np.array([[.6,.4]]),
                        np.array([[.1]]),(.15,.10,.6),True)
        self.assertAlmostEqual(t['output'][1],1.)
        self.assertEqual(t['original'],1)

    def test_seal_and_counts(self):
        raw = m.read(m.PUBLIC)
        self.assertTrue(m.verify(raw))
        for k in ('center','same','wide'):
            bad = deepcopy(raw)
            bad['results'][k]['original']['both'] = 65
            bad['seal'] = m.prices.SEAL({k:v for k,v in bad.items() if k!='seal'})
            with self.assertRaises((ValueError,AssertionError,RuntimeError)):
                m.verify(bad)
        bad = deepcopy(raw)
        bad['buyer']['dual']['labor'][1] += .001
        with self.assertRaises((ValueError,AssertionError,RuntimeError)):
            m.verify(bad)
