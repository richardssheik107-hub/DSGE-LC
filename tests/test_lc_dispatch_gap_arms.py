import json
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_gap_arms as arms


class DispatchGapArmsTests(unittest.TestCase):
    def test_double_positive_pair_failure_and_relaxation(self):
        days = ('2025-03', '2025-05', '2025-06')
        a = np.zeros((64, 4))
        a[::2, 0] = .1
        a[1::2, 0] = -.1
        a[:, 3] = -a[:, 0]
        truth = np.array([[.02, 0., 0., .02], [.005, 0., 0., .02], [-.02, 0., 0., .02]])
        shifts = np.array([.125, 0., 0., .25])
        public, private = arms.score_rule([a+shifts]*3, truth+shifts, days)
        self.assertEqual(public['strict']['pb_both_positive_months'], 2)
        self.assertEqual(public['strict']['pb_both_positive_misses'], 2)
        self.assertEqual(public['relaxed']['pb_both_positive_misses'], 1)
        self.assertEqual(public['strict']['groups']['four']['shared'], 1)
        self.assertEqual(public['relaxed']['groups']['four']['shared'], 2)
        self.assertEqual(private['modes']['strict']['pb_monthly_misses'], list(days[:2]))
        self.assertEqual(private['modes']['relaxed']['four_monthly_misses'], [days[0]])
        self.assertNotIn(days[0], json.dumps(public, allow_nan=False))
        json.dumps(private, allow_nan=False)

    def test_missing_delayed_addresses_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'market addresses'):
            arms.score_rule([np.zeros((64, 4))], np.zeros((1, 4)), ('2026-03',))

    def test_joint_failure_need_not_be_a_double_positive(self):
        a = np.zeros((64, 4))
        a[::2, 0] = .1
        a[1::2, 0] = -.1
        a[:, 3] = -a[:, 0]
        public, private = arms.score_rule([a], np.array([[-.02, 0., 0., -.02]]), ('2025-05',))
        self.assertEqual(public['strict']['pb_both_positive_misses'], 0)
        self.assertEqual(private['modes']['strict']['pb_monthly_misses'], ['2025-05'])
