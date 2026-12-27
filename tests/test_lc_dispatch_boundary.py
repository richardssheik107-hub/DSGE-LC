import unittest
from fractions import Fraction as F
import numpy as np
from scripts.lc_evidence import dispatch_boundary as cert
from tests.test_lc_dispatch_restrict import one_month


class BoundaryTest(unittest.TestCase):
    def test_infeasible_dual_is_charged(self):
        # At 0<=x<=2 and -x-s<=-3 the minimum s is 1. A clipped,
        # overlarge multiplier must not certify 3 or 6 instead.
        M=np.array([[-1.],[0.]])
        b=np.array([-3.,2.])
        v=np.array([1.,0.])
        self.assertEqual(cert.dual_bound(M,b,v,np.array([-2.,5.]),2.),1.)
        self.assertEqual(cert.dual_bound(M,b,v,np.zeros(2),2.),0.)
        z=cert.dual_bound(np.array([[0.]]),np.array([-1.]),np.array([3.]),np.array([-1.]),1.)
        self.assertLessEqual(F(z),F(1,3))
        self.assertAlmostEqual(z,1/3)

    def test_original_and_relaxed_accounts(self):
        x=one_month(.4,.63)
        r=cert.start.evaluate(x,True)
        out=cert.evaluate(x,True,r)
        for mask in out.values():
            self.assertEqual(mask['variable']['both']['status'],'zero')
            self.assertEqual(mask['variable']['order']['status'],'zero')
            self.assertEqual(mask['title']['up']['status'],'zero')
            self.assertEqual(mask['title']['down']['status'],'positive')
            self.assertEqual(mask['title']['order']['status'],'positive')

    def test_higher_sales_needed_or_quantity_of_orders_must_rise(self):
        x=one_month(.2,.5)
        z=dict(cert.package(x,0,'inclusive'))
        self.assertEqual(z['up']['status'],'positive')
        self.assertEqual(z['down']['status'],'zero')
        self.assertAlmostEqual(z['both']['lower'],(.99-.2-.99*.1875*.2-.5)/.5)
        self.assertAlmostEqual(z['order']['lower'],(.99-.5)/(.2*(1.+.99*.1875))-1.)
