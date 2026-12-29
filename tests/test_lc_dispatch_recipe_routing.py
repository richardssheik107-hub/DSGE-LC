import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import dispatch_recipe_routing as r


class DedicatedRoutes(unittest.TestCase):
    def test_public_receipt_and_false_pairing(self):
        report = r.read(r.PUBLIC)
        r.verify(report)
        case = report['cases']['printed']['gross']['monthly']
        case['pairs']['up']['original_transitions'][0][0] += 1
        with self.assertRaises(ValueError):
            r.check_case(case)

    def test_batch_not_pickup(self):
        c = np.array([3.,2.,1.,4.,2.])
        b = r.batch(c[2:],c[1:-1],c[:-2])
        altered = c.copy()
        altered[2] = 0.
        after = r.batch(altered[2:],altered[1:-1],altered[:-2])
        np.testing.assert_allclose(b-after,c[2]*r.K)
        self.assertGreater(r.K.sum(),1.)
        self.assertNotAlmostEqual(b[0],.75*c[1]+.25*c[0])

    def test_shared_endpoint_not_loose_ratio(self):
        lo = np.array([9.,8.,10.])
        hi = np.array([11.,10.,11.])
        g = np.array([2.,2.,5.])
        rate,cap = r.limits(lo,hi,g)
        self.assertAlmostEqual(cap,11./5.)
        self.assertAlmostEqual(rate,cap/28.)
        self.assertLess(rate,cap/lo.sum())
        with self.assertRaises(ValueError):
            r.limits(hi,lo,g)

    def test_rate_vs_direct_endpoint_lp(self):
        rng = np.random.default_rng(923)
        for _ in range(15):
            lo = rng.uniform(1.,3.,3)
            hi = lo+rng.uniform(.10,1.,3)
            g = rng.uniform(.1,2.,3)
            # Unknowns are first shares, reciprocal total, permitted ratio.
            x = np.eye(5)
            rows = np.vstack([x[:3]-hi[:,None]*x[3],lo[:,None]*x[3]-x[:3],
                              g[:,None]*x[4]-x[:3]])
            lp = linprog(-x[4],A_ub=rows,b_ub=np.zeros(9),A_eq=[x[:3].sum(0)],b_eq=[1.])
            self.assertTrue(lp.success)
            self.assertAlmostEqual(-lp.fun,r.limits(lo,hi,g)[0])

    def test_common_unit_against_tonnes_lp(self):
        rng = np.random.default_rng(1923)
        lo = np.array([[2.,3.,2.],[1.,2.,2.],[4.,2.,1.]])
        hi = lo+1.
        g = rng.uniform(.3,1.3,(3,3))
        q = rng.uniform(.9,1.2,16)
        toll = rng.uniform(.05,.5,(16,3))
        test = r.fixed(q,toll,lo[0],hi[0],g[0],r.limits(lo,hi,g)[1])
        for i in range(len(q)):
            for h in (1,2,3):
                # Direct tonnes y(t,i) and the common conversion, no ratios.
                x = np.eye(3*h+1)
                a = (g[:h]*toll[i,:h,None]).reshape(-1,1)*x[-1]-x[:-1]
                lp = linprog(np.zeros(len(x)),A_ub=a,b_ub=np.zeros(3*h),
                             A_eq=[x[:3].sum(0)-q[i]*x[-1]],b_eq=[0.],
                             bounds=list(zip(lo[:h].ravel(),hi[:h].ravel()))+[(0.,None)])
                self.assertIn(lp.status,[0,2])
                self.assertEqual(test[i,h-1],lp.status==2)

    def test_no_restoration_if_different_lot_binds(self):
        q = np.ones((1,3))
        c = np.full_like(q,.2)
        b = np.array([[.30,.43,.50]])
        y = np.ones((3,3))
        a,removed,cut,_,_ = r.screens(q,c,b,y,y,5.*y/3.)
        np.testing.assert_equal(a,[[2,2]])
        np.testing.assert_equal(removed,[[3,3]])
        self.assertGreater(cut[0],1.)
        b[0,2] = .4
        np.testing.assert_equal(r.screens(q,c,b,y,y,5.*y/3.)[1],[[0,0]])

    def test_total_failure_does_not_imply_toll_failure(self):
        y = np.ones((3,3))
        q = np.array([[1.,1.2,1.]])
        self.assertFalse(r.overlap(q,y,y).any())
        self.assertFalse(r.fixed(q[:,0],np.full((1,3),.1),y[0],y[0],y[0],np.ones(3)).any())

    def test_hold_all_other_signs_fixed(self):
        z = np.ones((1,4096))
        flag = np.zeros_like(z,dtype=bool)
        flag[0,[0,256,257]] = True
        z[0,[256,257]] = 2.
        first = 2*flag.astype(int)
        first[0,1] = 1
        report = r.paired(z,z,flag,first)
        transition = report['up'].pop('original_transitions')
        self.assertEqual(transition[1][2],1)
        self.assertEqual(transition[0][2],0)
        self.assertEqual(report['up'],dict(n=2,orders_up=2,both=1,negative_only=0,
                                            positive_only=1,positive_only_orders_up=1))
        self.assertEqual(report['flat']['n'],2046)


if __name__=='__main__':
    unittest.main()
