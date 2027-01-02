"""Small constructed examples. No private terminal data required."""
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence.term_support import (
    order_conflict, readout, separation, summary, support_rank, verify_roll,
)


class LocalSupport(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((1, 2, 23, 17))
        self.x[0, :, :4, 9:] = np.eye(8).reshape(2, 4, 8)
        self.target = np.zeros((1, 2, 7))

    def test_quote_telescope_and_fixed_entry(self):
        x = np.zeros_like(self.x)
        x[:, :, 5] = x[:, :, 0] + x[:, :, 3] - x[:, :, 14]
        x[0, 0, 6, 0] = .4
        x[0, 0, 15, 0] = .1
        x[0, 1, 14, 0] = .5
        x[0, 1, 5, 0] = -.5
        verify_roll(x)
        self.assertEqual(readout(x, 'both', False).shape[1], 12)
        self.assertEqual(readout(x, 'both', True).shape[1], 10)
        self.assertAlmostEqual(readout(x, 'both', True)[0, 4, 0], .5)
        x[0, 1, 14, 0] += .02
        x[0, 1, 5, 0] -= .02
        with self.assertRaises(ValueError):
            verify_roll(x)

    def test_zero_and_one_remaining_contrast(self):
        x = self.x
        self.assertEqual(support_rank(readout(x[..., 1:], 'none', False))['rank'], 0)
        x[0, 0, 6, 1] = 1.
        self.assertEqual(support_rank(readout(x[..., 1:], 'far', False))['rank'], 1)

    def test_positive_gap_and_parameter_box(self):
        x = self.x
        x[0, 0, 5, 1] = 1.
        self.target[0, 0, 5] = .0109
        self.assertGreater(separation(x, self.target, .0005)[0, 0], 0.)
        self.assertLess(separation(x, self.target, .001)[0, 0], 0.)

    def test_one_parameter_changes_both_readings(self):
        x = self.x
        x[0, 0, 5] = x[0, 0, 0]
        x[0, 0, 5, 3] = x[0, 0, 0, 3] = 5.
        self.target[0, 0, 5] = -.011
        self.assertGreater(separation(x, self.target, .001)[0, 0], 0.)

    def test_sign_restriction(self):
        x = self.x
        x[0, 0, 5] = x[0, 0, 0]
        self.target[0, 0, 0] = .003
        self.target[0, 0, 5] = -.015
        self.assertGreater(separation(x, self.target, 0.)[0, 0], 0.)
        self.target[0, 0, 0] = -.003
        self.assertLess(separation(x, self.target, 0.)[0, 0], 0.)

    def test_exact_witness_not_rejected(self):
        rng = np.random.default_rng(20270102)
        x = self.x
        for _ in range(32):
            x[0, :, 5:7, 9:] = rng.standard_normal((2, 2, 8))
            x[0, :, :, 1:9] = rng.standard_normal((2, 23, 8))
            w = np.r_[rng.uniform(-.001, .001, 8), rng.standard_normal(8)]
            y = x[0, :, :7, 1:] @ w
            self.assertTrue(np.all(separation(x, y[None], .001) <= 0.))

    def test_nonidentifiable_nuisance_is_unresolved(self):
        self.x[0, :, :, 16] = self.x[0, :, :, 15]
        self.assertTrue(np.isnan(separation(self.x, self.target, 0.)).all())

    def test_same_market_move_and_opposite_residual_are_distinct(self):
        y = np.zeros((3, 7))
        y[1, 5] = .2
        intent = np.zeros((3, 7, 1))
        intent[:, 5:7, 0] = [1., -1.]
        target = np.full((3, 2, 7), .1)
        target[2, 1, 5:7] = .01
        result = order_conflict(y, intent, target, np.array([0, 0, 1]))
        self.assertEqual(result['close']['same_observed_sign'], 2)
        self.assertEqual(result['close']['same_correction_impossible'], 1)
        self.assertEqual(result['settle']['same_correction_impossible'], 0)

    def test_unknown_input_rejected(self):
        with self.assertRaises(ValueError):
            summary(Path(__file__))
