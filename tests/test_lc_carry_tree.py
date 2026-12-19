"""Portable numerical identities and archived controls. No confidential data required."""
import unittest
from itertools import combinations
from math import comb

import numpy as np

from scripts.lc_evidence import carry_choice as c, carry_tree as t, carry_tree_check as ta
from scripts.lc_evidence import release_influence as e, release_count as count
from scripts.lc_evidence.record import read


class CarryTests(unittest.TestCase):
    def test_signed_score_extrema(self):
        rng = np.random.default_rng(1010)
        p, q = rng.normal(size=(2,5,11))
        for k in (1,2,3,6):
            cuts = list(combinations(range(p.shape[1]), k))
            brute = np.asarray([e.routes.corr(np.delete(p,j,axis=1), np.delete(q,j,axis=1)) for j in cuts])
            n, low, high, _, _ = e.limits(p,q,k)
            self.assertEqual(n,len(cuts))
            np.testing.assert_allclose(low, brute.min(axis=0),atol=1e-12)
            np.testing.assert_allclose(high, brute.max(axis=0),atol=1e-12)
            for i in range(p.shape[0]):
                a,b = p[i]-p[i].mean(), q[i]-q[i].mean()
                score, witness, tried, bound = count.count(a,b,k)
                def cross(j):
                    x,y = np.delete(a,j), np.delete(b,j)
                    return (x-x.mean())@(y-y.mean())
                self.assertAlmostEqual(score, min(map(cross,cuts)), places=11)
                self.assertAlmostEqual(score, cross(witness), places=11)
                self.assertEqual(tried+bound, comb(11,k))

    def test_observed_robustness(self):
        market = e.validate(read(e.OUT))
        threshold = count.validate(read(count.OUT))
        self.assertEqual(len(threshold['results']),9)
        self.assertGreater(market['full']['r'],0.4)
        self.assertGreater(threshold['results'][-2]['min_corr'],0)
        self.assertLess(threshold['results'][-1]['min_corr'],0)

    def test_three_date_schur(self):
        gen = np.random.default_rng(351)
        n,k = t.B,t.D
        def draw(a):
            return gen.normal(scale=.003,size=(a,k,k))
        mat = (np.eye(k)+draw(1)[0], draw(n), draw(n), np.eye(k)+draw(n),
               draw(n*n), draw(n*n), draw(n*n), np.eye(k)+draw(n*n))
        residual = gen.normal(size=(t.R,k))
        delta, report = t.step(mat,residual)
        np.testing.assert_allclose(t.product(mat,delta),-residual,rtol=0,atol=1e-12)
        self.assertLess(report['linear'],1.e-12)
        self.assertEqual(ta.key((1,14)),7)
        self.assertEqual(ta.key((15,15)),63)
        self.assertEqual(ta.key((6,8)), ta.key((7,9)))

    def test_two_date_schur(self):
        gen = np.random.default_rng(352)
        n,k = c.N,c.K
        mat = (np.eye(k+1),gen.normal(scale=.01,size=(n,k+1,k)),
               gen.normal(scale=.02,size=(n,k,k+1)),np.tile(np.eye(k),(n,1,1)))
        residual = gen.normal(size=k*(1+n)+1)
        delta, report = c.newton(mat,residual)
        self.assertAlmostEqual(float(np.max(abs(c.product(mat,delta)+residual))),0,places=11)
        self.assertLess(report['linear'],1.e-12)


    def test_carry_inequality_rank(self):
        from scripts.lc_evidence import carry_rank as study
        p = np.array([.02,.01,.99])
        def state(i, f, low=0.):
            return dict(stock=i, F=f, rate=1., P=p[2]*f-p[0]-p[1]*i+low,
                        D=1.+p[2]*.2-i,Q=1.,opening=.2)
        A, b, X, y = study.matrix([state(0.,.9,.1)],1.,0.,False)
        self.assertEqual(X.shape,(0,3))
        self.assertIsNone(study.witness(A,b,-np.eye(3)[1],p)[0])
        positive = [state(.01,.9),state(.03,.99),state(.2,1.2)]
        A,b,X,y = study.matrix(positive,1.,0.,True)
        np.testing.assert_allclose(X@p,y,rtol=0,atol=1e-14)
        for v in (-1.,1.):
            for i in range(3):
                optimum,gap,vio,_ = study.witness(A,b,v*np.eye(3)[i],p)
                self.assertLess(abs(optimum-p[i]),1.e-5)
                self.assertLess(max(gap,vio),1.e-7)

    def test_full_node_accounting(self):
        from scripts.lc_evidence import carry_summary as q
        rec = q.validate(read(q.OUT))
        self.assertEqual(len(rec['joint']),14)
        self.assertEqual(len(rec['tree']+rec['signs']),11)
        for v in rec['joint']+rec['tree']+rec['signs']:
            if not v['passed']:
                self.assertTrue(v.get('error') or v.get('reason'))
                continue
            self.assertLessEqual(abs(v['P']+rec['linear']+rec['quadratic']*v['stock']-
                                     rec['alpha']*v['F']/v['rate']-v['E24']),1.e-8)
            for row in v['levels']:
                self.assertEqual(row['bad'],0)
                self.assertEqual(row['n'],16**row['depth'])

    def test_rank_and_price_envelope(self):
        from scripts.lc_evidence import carry_rank as q
        rec = q.validate(read(q.OUT))
        self.assertTrue(all(x['low']<=x['truth']+1e-7 for x in rec['rows']))
        self.assertGreater(max(x['active'] for x in rec['rank']),2)

    def test_summary_fails_closed(self):
        from scripts.lc_evidence import carry_summary as q
        v = read(q.OUT)
        v['tree'][2]['levels'][1]['bad'] = 1
        with self.assertRaises(ValueError):
            q.validate(v)
        v = read(q.OUT)
        v['signs'][0]['ratio'] = .35
        with self.assertRaises(ValueError):
            q.validate(v)


if __name__=='__main__':
    unittest.main()
