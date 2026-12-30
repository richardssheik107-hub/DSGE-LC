"""Common storage requires resource conservation as well as a market comparison."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import (dispatch_common_model as model, dispatch_common_book as book,
                                 dispatch_common_trial as trial)
from scripts.lc_evidence.record import read


class Common(unittest.TestCase):
    def test_exact_buyer_bill_and_shadow_use(self):
        p = SimpleNamespace(storage_linear=.02, storage_quadratic=.05,inventory_survival=.99,
                            alpha_s=.15,alpha_c=.10)
        m = SimpleNamespace(p=p,flex_k=1.,c0=SimpleNamespace(flexible=2.),qref=3.)
        t = SimpleNamespace(core=SimpleNamespace(m=m))
        one = np.ones(2)
        x,v = np.zeros((2,28)),np.zeros((2,33))
        x[:,27] = .5
        v[:,32] = .1
        U = (2.+.99*.5-.3)*one
        z = dict(buyer_open=.5*one,buyer_stock=.3*one,buyer_use=U,
                 buyer_fee=(.02*.3+.025*.3**2)*one,ds=one,picked=one,
                 pb=one,yb=4.*U,spot=one,pool_marginal_f=one,pool_marginal_l=one,flex_price=one)
        self.assertLess(np.max(book._carry(t,x,v,z)),1.e-12)
        for k in z:
            wrong = dict(z)
            wrong[k] = z[k]+.001
            self.assertGreater(np.max(book._carry(t,x,v,wrong)),1.e-8,k)

    def test_identical_children_single_charge(self):
        t = object.__new__(model.Common)
        p = SimpleNamespace(beta=.99,gamma=np.array([1.,1.,2.,1.]),
                            storage_linear=.02,storage_quadratic=.05)
        t.m = SimpleNamespace(p=p,prob=np.ones(16)/16)
        t.prob = np.ones(8)/8
        u = dict(consumption=np.ones((1,4)),flex_price=np.ones(1),buyer_stock=np.array([.3]))
        for size in (8,16):
            v = dict(consumption=np.ones((size,4)),flex_price=np.ones(size)*1.1)
            self.assertAlmostEqual(t.raw_gap(u,v)[0],1.+.02+.015-.99**2*1.1)

    def test_unchanged_original_coordinates(self):
        a = [np.ones((8**i,27)) for i in range(5)]
        for q in model.extend(a):
            self.assertEqual(q.shape[1],28)
            self.assertTrue((q[:,27]==0.).all())
            self.assertTrue((q[:,:27]==1.).all())

    def test_inventory_mapping_can_reverse_an_exclusion(self):
        x = np.array([0.,1.,1.])
        y = np.array([1.,1.15,2.])
        self.assertEqual(trial.compatible(y,x,(1.14,1.16)),dict(strict=1,relaxed=1,affine=3))

    def test_subgroup_does_not_explain_monthly_sign(self):
        a = read(trial.PUBLIC)
        x = a['subgroup']
        self.assertEqual(x['n'],12)
        self.assertTrue(all(n==12 for n in x['monthly'].values()))
        self.assertAlmostEqual(x['gate']/x['inflow'],.3446,places=4)
        self.assertLess(a['change']['2026-03']['gate_out'],0.)
        x['gate'] *= -1.
        with self.assertRaises(ValueError):
            trial.verify(a)

    def test_quote_support_bounds(self):
        x = read(trial.PUBLIC)
        x['pricing']['common']['close']['two_levels']['shift'] = -5.
        with self.assertRaises(ValueError):
            trial.verify(x)

    def test_root_not_reset(self):
        r = read(trial.PUBLIC)
        self.assertTrue(trial.verify(r))
        for k in ('inventory','plant_stock'):
            z = deepcopy(r)
            z['change']['2026-01'][k] = 0.
            with self.assertRaises(ValueError):
                trial.verify(z)

    def test_neither_one_mark_nor_means_substitute_for_joint_fit(self):
        q = read(trial.PUBLIC)
        self.assertFalse(q['decision']['four'])
        self.assertFalse(q['decision']['joint_repricing'])
        z = deepcopy(q)
        a = z['market']['common']['2026-03']['close']
        a.update(four=1,quantity_plant_legs=1)
        self.assertFalse(trial.gate(z['market'])['four'])
        for k in ('branches','max_error','expand'):
            r = deepcopy(q)
            r[k] = 99999
            with self.assertRaises(ValueError):
                trial.verify(r)


if __name__=='__main__':
    unittest.main()
