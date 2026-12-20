"""Portable checks for the operating-stock measurement experiment."""
from itertools import product
import copy
import unittest

import numpy as np

from scripts.lc_evidence import stock_shape as shape


class StockShape(unittest.TestCase):
    def test_impulse_covariance_all_binary_histories(self):
        # Include an innovation before the first measured change.
        ir=np.array([[[1.,2.,-.4]],[[.7,1.,.1]],[[.3,0.,-.1]],[[.25,.5,.2]]])
        a=shape.load(ir)
        expected=shape.expected(a,1)
        trial=[]
        for signs in product((-1.,1.),repeat=4):
            path=np.array([np.array([np.convolve(signs,col)[t] for col in ir[:,0].T]) for t in range(4)])
            np.testing.assert_allclose(path,np.einsum('ijk,j->ik',a,signs),atol=1e-14)
            trial.append(np.cov(np.diff(path,axis=0).T))
        np.testing.assert_allclose(expected,np.mean(trial,axis=0),atol=1e-14)

    def test_fixed_share_exact_or_incompatible(self):
        data=dict(level=2.,flow=4.,q=.2,p=.1)
        x=shape.fixed_share(dict(level=.5,flow=1.,q=.2,p=.1),data)
        self.assertEqual((x['b_star'],x['shape'],x['mismatch']),(.25,1.,0.))
        y=shape.fixed_share(dict(level=.5,flow=.5,q=.025,p=.05),data)
        self.assertAlmostEqual(y['shape'],.5)
        self.assertAlmostEqual(y['per_q'],4.)
        self.assertAlmostEqual(y['mismatch'],1/3)
        for b in np.linspace(0,1,501):
            self.assertGreaterEqual(max(abs(b/.25-1),abs(b/.125-1))+1e-13,y['mismatch'])

    def test_fraction_bound(self):
        data=dict(level=1.,flow=1.,q=1.,p=1.)
        v=shape.fixed_share(dict(data,level=2.,flow=2.),data)
        self.assertEqual((v['b_star'],v['mismatch']),(1.,.5))

    def test_no_correlation_for_no_stock(self):
        obs=shape.links(0.,np.diag([1.,2.,0.]))
        self.assertIsNone(obs['pi'])
        self.assertIsNone(obs['qi'])
        gap=shape.fixed_share(obs,dict(level=1.,flow=1.))
        self.assertEqual(gap['b_star'],0.)
        self.assertIsNone(gap['shape'])
        with self.assertRaises(ValueError):
            shape.links(0.,np.eye(3))

    def test_frozen_summary(self):
        v=shape.validate(shape.read(shape.OUT))
        self.assertEqual((v['scope']['first_index'],v['scope']['n']),(43,26))
        positive=[r for r in v['cases'] if r['level']]
        self.assertEqual(len(positive),20)
        self.assertLess(max(r['b_flow'] for r in positive),min(r['b_level'] for r in positive))
        self.assertTrue(all(r['shape']<1<r['per_q'] and r['pq']<0 for r in positive))
        self.assertTrue(v['path_extrema']['shape'][1]<1<v['path_extrema']['per_q'][0])
        broken=copy.deepcopy(v)
        broken['cases'][2]['b_level']+=.01
        with self.assertRaises(ValueError):
            shape.validate(broken)
        broken=copy.deepcopy(v)
        broken['cases'][0]['pi']=0.
        with self.assertRaises(ValueError):
            shape.validate(broken)


if __name__=='__main__':
    unittest.main()
