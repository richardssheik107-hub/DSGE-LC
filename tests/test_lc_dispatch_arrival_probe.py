import unittest
from types import SimpleNamespace

import numpy as np

from scripts.lc_evidence import dispatch_arrival_probe as p


def frame(begin,buy,use,lock):
    begin,buy,use,lock = map(np.asarray,(begin,buy,use,lock))
    end = begin[:,None]+buy-use
    return begin,np.stack((buy,use,end,buy-1.,end-1.),axis=-1),use,lock


class ArrivalProbe(unittest.TestCase):
    def test_discount_tilt_and_parent_cancellation(self):
        model = SimpleNamespace(beta=.97,gamma=[1.,2.])
        before = np.array([1.,10.])
        after = np.tile(np.arange(1.,9.),(2,1))
        a,b = [p.weights(model,before,after,k) for k in 'AB']
        p.same(a,b)
        p.same(a[0],a[1])
        self.assertGreater(a[0,0],.125)
        p.same(a.sum(1),1.)

    def test_two_locks_use_realized_opening(self):
        begin = np.array([.3])
        buy = np.array([[1.3]+[.9]*7])
        use = np.array([[1.25]+[.75]*7])
        lock = np.array([.95])
        first = frame(begin,buy,use,lock)
        begin2 = first[1][0,:,2]
        buy2 = np.ones((8,8))
        use2 = np.full((8,8),.95)
        use2[0,1] = 1.27
        a,b = [p.replacement(first,frame(begin2,buy2,use2,np.ones(8)),k) for k in 'AB']
        for k in a:
            p.same(a[k],b[k])
        p.same(a['first'][0,0],0.)
        self.assertTrue(np.all(a['second_only']>0.))
        p.same(a['second'][0,0,1],-.27)
        p.same(a['need1'],.95)
        p.same(a['need_both'],1.22)
        p.same(a['short_of_common_both'],.27)
        bound = p._need(np.column_stack((a['need_both'],a['short_of_common_both'])))
        self.assertEqual((bound['n'],bound['lock_below']),(1,1))
        bad = frame(begin2+.1,buy2,use2,np.ones(8))
        with self.assertRaises(AssertionError):
            p.replacement(first,bad,'B')

    def test_allocation_of_factorial_variance(self):
        d,c,j = p.SIGNS.T
        buy = 2.+.2*d-.4*c*j
        use = 1.+.1*c
        stock = .9+.06*j
        b = np.stack((buy,use,stock,buy-1.,stock-1.),axis=1)[None]
        a,q = [p.effects(b,k) for k in 'AB']
        for k in a:
            p.same(a[k],q[k])
        p.same(a['coefficients'][0,:,0],[.2,0.,0.,0.,0.,-.4,0.])
        result = p.movements([b],'A')
        self.assertEqual(result['spread']['nonconstant'],1)
        p.same(result['arrival_variance_share']['cost_investment'],.8)
        p.same(result['contrasts']['z_omega']['arrival'],.4)
        p.same(result['within_parent_corr']['use'],0.)

    def test_ragged_archive_agreement(self):
        p.compare([[1.,2.],[[3.],[4.]]],[[1.,2.],[[3.],[4.+p.TOL/2.]]])
        with self.assertRaises(AssertionError):
            p.compare([[1.,2.],[[3.],[4.]]],[[1.,2.],[[3.],[4.+2*p.TOL]]])

    def test_nonvariation_and_stock_boundary(self):
        first = frame([1.],np.ones((1,8)),np.ones((1,8)),[1.])
        zero = p.movements([first[1]],'B')
        self.assertEqual(zero['spread']['nonconstant'],0)
        self.assertEqual(sum(zero['arrival_variance_share'].values()),0.)
        test = p.counts_stock(np.array([-.05,-p.TOL/2.,0.,1.]))
        self.assertEqual((test['below'],test['near']),(1,2))
        self.assertEqual(test['max_shortfall'],.05)


if __name__=='__main__':
    unittest.main()

