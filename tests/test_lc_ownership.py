import unittest
from itertools import product

import numpy as np

from scripts.lc_evidence import order_match as matched, owner_mix as mix, receipt_bounds as cash
from scripts.lc_evidence import stock_partition as stock
from scripts.lc_evidence.record import read


class TestOwnership(unittest.TestCase):
    def test_impulse_weighting(self):
        rng = np.random.default_rng(54)
        p = rng.normal(size=11)
        y = rng.normal(size=12)
        q = np.diff(y)
        x = p-p.mean()
        z = q-q.mean()
        expected = np.array([x@z,x[:-1]@z[1:],x[1:]@z[:-1]])/(x@x)
        B = mix.basis(p)
        np.testing.assert_allclose(B@y,expected,atol=1e-11)
        # Changing a constant toll fraction cannot change any growth moment.
        np.testing.assert_allclose(B@(y+np.log(.76)),expected,atol=1e-11)
        np.testing.assert_allclose(B@(y+np.arange(12)*.12),expected,atol=1e-11)

    def test_adversarial_box(self):
        p = np.array([.2,-.3,.1,.4])
        y = np.r_[0.,np.cumsum(p)]
        f = mix.sign_threshold(p,y)
        def envelope(scale):
            return min(mix.basis(p)[0]@(y-scale*np.array(v)) for v in product([0.,1.],repeat=5))
        a = -np.log1p(-f)
        self.assertAlmostEqual(envelope(a),0)
        self.assertGreater(envelope(a*.999),0)
        r,_ = mix.program(mix.basis(p)[:1],y,[0.],np.full(5,a/2))
        self.assertFalse(r['feasible'])
        self.assertAlmostEqual(r['distance'],.5)

    def test_detrended_triplet(self):
        L = np.array([3.,4.,3.])
        v = mix.triangle(L,0,np.zeros(3))
        self.assertAlmostEqual(v['lower'],1-np.exp(-1))
        self.assertAlmostEqual(v['sd_floor'],np.sqrt(2))
        self.assertAlmostEqual(mix.triangle(L+np.arange(3)*2,.1,None)['lower'],
                               mix.triangle(L,.1,None)['lower'])

    def test_sign_and_level_are_separate(self):
        v = mix.validate(read(mix.OUT))
        t = v['studies'][1]['tests'][1]
        self.assertTrue(t['zero_contemporaneous']['feasible'])
        self.assertFalse(t['R7_contemporaneous']['feasible'])
        self.assertGreater(t['scale']['sd_floor'],v['studies'][1]['sigma'])
        self.assertEqual([a['first'] for a in v['studies']],[None]*3)

    def test_stock_aging_and_infeasible_proof(self):
        q = np.ones(4)
        s = np.array([.7,1.4,1.,.5])
        p = np.array([1.,0.,-1.])
        def solve(life,cap):
            return stock.optimize(q,s,p,1.,1,life,False,cap)
        self.assertAlmostEqual(solve(1,None)[0]['value'],.4)
        r,_,_ = solve(1,.2)
        self.assertFalse(r['ok'])
        self.assertGreater(r['separation'],0)
        r,vals,_ = solve(2,.2)
        self.assertTrue(r['ok'])
        np.testing.assert_allclose(vals[:,:3].sum(axis=1),s)
        self.assertGreater(r['value'],0.)

    def test_ledger_consistency(self):
        v = stock.validate(read(stock.OUT))
        self.assertEqual(sum(not r['ok'] for r in v['checks']),32)
        for t in v['exception']:
            row = next(r for r in v['checks'] if r['date']==t['date'] and r['a']==t['a'] and
                       r['reserved']==1 and r['life']==1 and not r['sign'] and r['multiple']==0)
            self.assertAlmostEqual(t['lower'],row['value'])
            self.assertGreater(t['lower'],2*v['cap'])

    def test_repricing_timing(self):
        r = cash.validate(read(cash.OUT))
        contracts = read(cash.filing.OUT)['procurement']['contracts']
        yearly = read(cash.filing.OUT)['procurement']['annual']
        _,_,i,t,l = cash.matrix(contracts,yearly,np.ones(24),'tons_only',True)
        self.assertTrue((l>=0).all())
        self.assertTrue((l[t>=12]>=2).all())
        self.assertEqual(set(t[i==3]),set(range(7,14)))
        self.assertGreater(r['cases'][2]['values']['jan21'][0],r['independent']['comparable']-1e-5)
        self.assertFalse(r['cases'][6]['feasible'])

    def test_receipt_physical_limit(self):
        A = np.array([[1.,1.],[-1.,-1.],[1.,0.]])
        x,_,gap = cash.optimize(A,np.array([3.,-3.,2.]),np.array([0.,1.]))
        self.assertLess(gap,1e-7)
        self.assertAlmostEqual(x[1],1.)
        x,_,s = cash.optimize(A,np.array([3.,-4.,2.]),np.array([0.,1.]))
        self.assertIsNone(x)
        self.assertGreater(s,0.)

    def test_order_support(self):
        m = matched.validate(read(matched.OUT))
        self.assertEqual(m['sets'][0]['overlap'],[])
        self.assertTrue(all(not t['issue_month'] for t in m['sets']))
        self.assertTrue(all(t['plan']['gap']>0 for t in m['sets']))
        self.assertLess(m['sets'][0]['after5']['gap'],0)
        self.assertGreater(m['sets'][-1]['after5']['gap'],0)
        self.assertAlmostEqual(matched.per_day(100*(29/31-1),'2024-01'),0)

    def test_publication_day_is_never_a_return_endpoint(self):
        d = [('2024-01-%02d'%i,float(i)) for i in range(1,12)]
        a = matched.lang.endpoints(d,'2024-01-06 11:20',4)
        d[5] = (d[5][0],1000.)
        self.assertEqual(a,matched.lang.endpoints(d,'2024-01-06',4))
        self.assertIsNone(matched.lang.endpoints(d,'2024-01-06',5)[1][0])
        self.assertIsNone(matched.lang.effect([], [1.])['gap'])
        with self.assertRaises(ValueError):
            matched.lang.code('订单转移','2023-11')


if __name__=='__main__':
    unittest.main()
