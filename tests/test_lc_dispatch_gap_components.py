"""Synthetic checks for the #783 joint price-leg support calculation."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scripts.lc_evidence import dispatch_gap_components as gap


class GapComponents(unittest.TestCase):
    def test_arithmetic_quote_and_jensen_terms_are_separate(self):
        spot = np.array([2., 10.])
        quote = np.array([2.15, 10.3])
        future = np.array([[1.6, 2.8]*4, [8., 12.]*4])
        result = gap.components(spot, quote, future)
        average = future.mean(axis=1)
        assert_allclose(result['level_premium'], (average-quote)/spot)
        assert_allclose(result['arithmetic'], np.log(average/spot))
        assert_allclose(result['geometric'], np.log(future/spot[:, None]).mean(1))
        assert_allclose(result['basis'], result['geometric']+result['jensen']-result['risk'])
        self.assertTrue(np.all(result['jensen'] > 0.))
        self.assertGreater(result['risk'][0], 0.)
        self.assertLess(result['risk'][1], 0.)

    def test_direction_uses_the_same_address_and_can_hold_the_old_mean(self):
        errors = np.zeros((4, 4))
        errors[:, 0] = [1., 1., -1., -1.]
        basis = np.array([-.02, -.01, .03, .04])
        target = np.array([1., 0., 0., .03])
        wrong_joint = gap.joint_events(errors, target, basis, .01, .04)
        assert_array_equal(wrong_joint['strict'], [False, False, False, False])
        # Raising the mean weakens the observation's centered target but does not
        # change the within-month centered direction of the replacement quote.
        shifted = gap.joint_events(errors, target, basis+.025, .035, .04)
        assert_array_equal(shifted['strict'], wrong_joint['strict'])
        assert_array_equal(shifted['relaxed'], [True, True, False, False])
        fixed = gap.joint_events(errors, target, basis+.025, .01, .04)
        assert_array_equal(fixed['relaxed'], wrong_joint['relaxed'])

    def test_risk_permutation_upper_bound_and_addresswise_scale(self):
        arithmetic = np.array([-.004, -.003, .001, .006])
        risk = np.array([-.0001, .00003, -.0005, .00057])
        allowed = np.array([True, True, False, False])
        result = gap.risk_pressure(arithmetic, risk, allowed, 1)
        self.assertAlmostEqual(result['arithmetic_best_bp'], -30.)
        self.assertAlmostEqual(result['permuted_best_bp'], -25.)
        self.assertAlmostEqual(result['fixed_shape_scale_infimum'], 40.)
        self.assertEqual(result, gap.risk_pressure(-arithmetic, -risk, allowed, -1))

    def test_exact_zero_with_unfavorable_risk_is_not_strict_support(self):
        result = gap.risk_pressure(np.array([0., -.01, .01]), np.array([.01, .01, -.02]),
                                   np.array([True, True, False]), 1)
        self.assertIsNone(result['fixed_shape_scale_infimum'])
        self.assertGreater(result['permuted_best_bp'], 0.)


if __name__ == '__main__':
    unittest.main()
