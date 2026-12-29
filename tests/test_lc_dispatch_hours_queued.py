"""Synthetic timing, aggregation and two-stage quote sensitivities for #911."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_hours_queued as q


class TestQueuedPayment(unittest.TestCase):
    def test_initial_vs_first_transition(self):
        roots,jumps = q.inputs((.2,.3))
        self.assertEqual(np.flatnonzero(roots[0]).tolist(),[0,23])
        self.assertEqual(np.flatnonzero(roots[1]).tolist(),[1])
        self.assertEqual(np.flatnonzero(roots[2]).tolist(),[24])
        self.assertEqual(jumps[3,1],.3)
        self.assertEqual(np.count_nonzero(jumps),1)
        raw = q.news((.2,.3))
        np.testing.assert_array_equal(raw[2:],roots[:2])
        with self.assertRaises(ValueError):
            q.inputs((.2,0.))

    def test_original_unit_radius_and_march(self):
        totals = np.arange(10.).reshape(2,5)/7
        prior = dict(passed=True,items=[None]*16+[dict(h=1.e-6,total=a) for a in totals])
        radius = np.array([.3,.7])
        row = dict(day='2026-03',opening=dict(radius=radius),jac=np.zeros((4,64,16)))
        row['jac'][:2,:,:5] = (totals*radius[:,None])[:,None]
        self.assertLess(q.panel(row,prior)['physical'],1.e-13)
        row['jac'][1,0,2] += .01
        with self.assertRaises(ValueError):
            q.panel(row,prior)
        row['jac']=row['jac'][:,:8]
        with self.assertRaises(ValueError):
            q.panel(row,prior)

    def test_common_marginal_utility_cancels(self):
        v = [np.zeros((8**j,32)) for j in range(3)]
        dv = [np.zeros_like(w) for w in v]
        for j in range(3):
            v[j][:,5] = np.arange(8**j)*.02
            dv[j][:,5] = j+1.
            dv[j][:,10] = 2.7
        dv[0][:,4] = .4
        np.testing.assert_allclose(q.price(v,dv,2.),[.6,1.6,2.6],rtol=0,atol=1.e-13)

    def test_reweighted_curve(self):
        rng = np.random.default_rng(911)
        v = [rng.normal(size=(8**j,32))*.2 for j in range(3)]
        dv = [rng.normal(size=w.shape) for w in v]
        def data(e):
            r,u,z = [x+e*y for x,y in zip(v,dv,strict=True)]
            def price(value,level):
                a = np.exp(-2*level[:,10]).reshape(-1,8)
                return (a*value.reshape(-1,8)).sum(1)/a.sum(1)
            p = price(np.exp(z[:,5]),z)
            return np.array([r[0,5],np.log(price(np.exp(u[:,5]),u)[0]),
                             np.log(price(p,u)[0])])-r[0,4]
        eps = 1.e-6
        central = (data(eps)-data(-eps))/(2*eps)
        np.testing.assert_allclose(q.price(v,dv,2.),central,rtol=0.,atol=1.e-9)

    def test_fixed_registration(self):
        self.assertEqual(len(q.registration()),64)
        self.assertEqual(q.h.COLUMNS,q.KEYS)


if __name__=='__main__':
    unittest.main()
