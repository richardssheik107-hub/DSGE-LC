"""Synthetic signed maturity trades and the portable #967 receipt."""
from copy import deepcopy
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_support_pilot as support


class PortfolioSupport(TestCase):
    def test_opposite_sides_at_near_limits(self):
        d = np.array([[[-.03, -.02], [.04, -.01], [0., 0.]]])
        h = np.array([[-2., 2., 0.]])
        g,u,margin,leg,side,v = support.vertices(d,h,2.)
        np.testing.assert_allclose(g,0.)
        np.testing.assert_allclose(u,0.)
        np.testing.assert_allclose(margin,[[.01,.03,0.]])
        np.testing.assert_array_equal(leg,[[2,2,2]])
        np.testing.assert_array_equal(side,[[-1,-1,0]])
        self.assertEqual(v.shape,(1,3,4))

    def test_third_leg_and_a_violated_near_condition(self):
        d = np.array([[[-.02,.01,-.08],[.03,.02,.01]]])
        h = np.array([[-.5,-.5]])
        g,u,margin,leg,side,v = support.vertices(d,h,.5)
        np.testing.assert_allclose(g,[[.06,.06]])
        np.testing.assert_allclose(u,[[.03,.03]])
        np.testing.assert_allclose(margin,[[-.06,.01]])
        np.testing.assert_array_equal(leg,[[3,2]])
        np.testing.assert_array_equal(side,[[-1,1]])
        np.testing.assert_allclose(v.max(axis=-1),g)

    def test_different_owners_value_same_payoffs_differently(self):
        y = np.array([[[1.,3.],[5.,7.]]])
        w = np.array([[[3.,1.],[1.,3.]]])
        np.testing.assert_allclose(support.conditional_values(y,w),[[[2.,4.],[4.,6.]]])

    def test_reject_inadmissible_near_position(self):
        with self.assertRaises(ValueError):
            support.vertices(np.ones((1,2)),np.array([2.]),1.)

    def test_portable_receipt_preserves_layers_and_delay(self):
        data = support.read(support.PUBLIC)
        support.verify(data)
        for keys,value in ((('endpoints','2_2','nodes'),1), (('delay','parent_two'),1),
                           (('endpoints','3_0','passed'),-1)):
            corrupt = deepcopy(data)
            target = corrupt
            for key in keys[:-1]:
                target = target[key]
            target[keys[-1]] = value
            corrupt['hash'] = support.seal({k:v for k,v in corrupt.items() if k!='hash'})
            with self.assertRaises(ValueError):
                support.verify(corrupt)
