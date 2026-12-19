import copy
import unittest

import numpy as np

from scripts.lc_evidence import learnability as a


class Learnability(unittest.TestCase):
    def test_calendar(self):
        sizes={'status':116,'repair':123,'wait35':256,'wait105':536,
               'cost_quarterly':126,'all_three':218}
        for key,n in sizes.items():
            spec=a.PLAN['designs'][key]
            masks=a.masks(spec)
            self.assertEqual(sum(map(len,masks.values())),n)
            if key=='cost_quarterly':
                np.testing.assert_equal(masks['M'],np.diff(np.eye(35)[2::3],axis=0))
            if key=='wait35':
                np.testing.assert_equal(masks['X'][:27,:35],a.fs.DATES['M'])
                np.testing.assert_equal(masks['X'][27],np.eye(70)[35]-np.eye(70)[34])

    def test_historical_operator(self):
        ir=np.random.default_rng(251).normal(size=(35,7,4))
        A=a.observed(a.triangular(ir,35),a.fs.LINK,a.PLAN['designs']['status'])
        np.testing.assert_array_equal(A,a.fs.observed(a.fs.raw_load(ir[:,:4])))

    def test_nested_signs_and_errors(self):
        seq=np.arange(12*a.HORIZON*2).reshape(-1,2)
        lo=a.errors(seq,a.PLAN['designs']['status'])
        xc=a.errors(seq,a.PLAN['designs']['commitment'])
        long=a.errors(seq,a.PLAN['designs']['wait105'])
        np.testing.assert_array_equal(lo,xc[:len(lo)])
        np.testing.assert_array_equal(lo[:140],long[:140])
        for j in range(4):
            np.testing.assert_array_equal(lo[140+j*35:175+j*35],long[560+j*140:595+j*140])

    def test_oracle_without_proxy_difference(self):
        ir=np.random.default_rng(151).normal(size=(35,7,4))
        design=a.PLAN['designs']['status']
        ir*=.001
        x=a.observed(a.triangular(ir,35),a.fs.LINK,design)
        ir[:,3]*=2
        ir[:,0]*=3
        y=a.observed(a.triangular(ir,35),(.5,.5,.01),design)
        d2,parts,_=a.oracle(x,y,design)
        self.assertLess(parts['X'],1.e-20)
        delta=a.triangular(ir,35)[0]*2/3
        self.assertAlmostEqual(d2,float(np.sum((delta-delta.mean(axis=0))**2)/.005**2),8)

    def test_local_risk(self):
        g=np.eye(9)
        v=np.eye(9)*.8
        result=a.spread(g,v,list(range(9)),np.ones(9))
        self.assertAlmostEqual(result['rho_m'],np.sqrt(.8))
        self.assertAlmostEqual(result['proxy_product'],np.sqrt(1.6))
        self.assertAlmostEqual(result['relative_scale'],np.sqrt(1.6))
        self.assertAlmostEqual(result['latent_corr'],np.sqrt(7.2))
        self.assertEqual(result['cost_loading_corr'],0.)

    def test_oracle_design(self):
        from scripts.lc_evidence import learnability_oracle as b
        s=b.validate(b.read(b.OUT))
        self.assertTrue(s['continuous']['below_80'])
        self.assertLess(s['grid'][0]['simultaneous_upper'],.8)
        self.assertGreater(s['grid'][1]['simultaneous_upper'],.8)
        self.assertAlmostEqual(b.radius(2*8192)*2,b.radius(4096))
        self.assertTrue(all(v%4==1 for v in b.hidden_set(np.ones((2,4,140)),16)[0]))

    def test_small_mixture(self):
        from scripts.lc_evidence import learnability_oracle as b
        rng=np.random.default_rng(471)
        x=rng.normal(size=(7,5))
        y=rng.normal(size=(9,7))
        trial=b.ref.signs(5)@x.T
        direct=b.logsumexp(-.5*np.sum((trial-y[:,None,:])**2,axis=2),axis=1)
        np.testing.assert_allclose(b.ref.ExactMixture(x).logdensity(y),direct,atol=1e-11)

    def test_global_source_and_corruption(self):
        r=a.read(a.OUT)
        v=a.validate(r)
        self.assertEqual(len(v['panels']),12)
        for k in v['panels'].values():
            self.assertAlmostEqual(k['pq'],-.3888383329341602,8)
        damaged=copy.deepcopy(r)
        damaged['summary']['panels']['status']['pairs'][0]['channels']['X']=.1
        with self.assertRaises(ValueError):
            a.validate(damaged)
