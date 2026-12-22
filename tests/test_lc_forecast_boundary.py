from itertools import product
import unittest

import numpy as np

from scripts.lc_evidence import forecast_boundary as f


class Endpoint(unittest.TestCase):
    def test_exhaustive(self):
        # b_t uses signs through t. y_t = b_t + next sign. x_t = y_{t-1}.
        n = 5
        u = np.eye(n+1)[1:]
        b = np.eye(n+1)[:n] + .7*np.eye(n,n+1,k=-1)
        y = b+u
        x = np.vstack([np.eye(n+1)[0],y[:-1]])
        a = f.exact(x,b,y)
        signs = np.asarray(list(product([-1.,1.],repeat=n+1)))
        z = (x-b)@signs.T
        err = u@signs.T
        C = (f.center(z.T)*f.center(err.T)).sum(1)/(n-1)
        d = C-(b@signs.T).var(0,ddof=1)/(2*n)
        self.assertAlmostEqual(float(np.mean(d)),a['expectation'])
        self.assertAlmostEqual(float(np.std(d)),a['sd'])
        self.assertAlmostEqual(a['raw'],float(np.mean(C)))
        self.assertGreater(float(np.max(d)),0.)

    def test_unrestricted_heterogeneous(self):
        # Nonstationary martingale differences. Predetermined b chosen for equality:
        # b_T-b_1 = 2 sum_{i<T} u_i, intermediate quotes midway between endpoints.
        n = 7
        signs = np.array(list(product([-1.,1.],repeat=2)))
        error = np.zeros((4,n))
        error[:,0],error[:,-1] = signs.T
        b = np.repeat(signs[:,:1],n,axis=1)
        b[:,0] = 0.
        b[:,-1] *= 2
        y = error+b
        x = np.c_[np.zeros(4),y[:,:-1]]
        r = f.statistics(x,b,y)
        self.assertAlmostEqual(float(r['excess'].mean()),0.)
        self.assertTrue(np.any(r['excess']>0.))

    def test_alignment_and_information(self):
        b = np.eye(4)
        x = np.eye(4)*2
        y = np.vstack([x[1:],x[:1]])
        with self.assertRaises(ValueError):
            f.exact(x,b,y)
        with self.assertRaises(ValueError):
            f.statistics(x,b,x)

    def test_public_scope(self):
        v = f.validate(f.read(f.OUT))
        self.assertEqual(len(v['market']),80)
        self.assertEqual(sum(len(g['tests']) for g in v['cases'].values()),495)
        self.assertGreater(v['market'][0]['excess'],0.)
