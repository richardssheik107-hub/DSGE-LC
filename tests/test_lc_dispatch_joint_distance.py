import json
import unittest

import numpy as np

from scripts.lc_evidence.dispatch_joint_distance import evaluate


def block(rows, size=64):
    return np.resize(np.asarray(rows, dtype=float), (size, 4))


def repeated(rows, truth):
    return evaluate([block(rows)] * 21 + [block(rows, 512)], np.tile(truth, (22, 1)))


class JointDistanceTests(unittest.TestCase):
    def test_separate_marginal_hits_cannot_form_a_joint_hit(self):
        result = repeated([[.05, .03, 0., .03], [.08, .05, 0., .03]], [.05, .05, 100., .03])
        json.dumps(result, allow_nan=False)
        for mode in ('raw', 'same_sign'):
            row = result[mode]
            self.assertEqual(row['distance']['P']['hit'], 22)
            self.assertEqual(row['distance']['Q']['hit'], 22)
            self.assertEqual(row['distance']['PQ']['hit'], 0)
            self.assertAlmostEqual(row['distance']['PQ']['mean'], .02)
            self.assertAlmostEqual(row['distance']['PQB']['median'], .02)
            self.assertEqual(row['marginal_both_without_joint'], 22)
            self.assertEqual(row['marginal_both_no_joint_sign'], 0)
            self.assertEqual(row['conditional']['Q_given_P']['below'], 22)
            self.assertEqual(row['conditional']['P_given_Q']['above'], 22)
        self.assertEqual(result['same_sign']['conditional_magnitude']['Q_given_P'], dict(smaller=22, larger=0))

    def test_interval_contains_truth_but_no_single_branch_reaches_it(self):
        result = repeated([[.05, -.08, 0., .03], [.05, -.02, 0., .03], [.08, -.05, 0., .03]],
                          [.05, -.05, 0., .03])
        for mode in ('raw', 'same_sign'):
            self.assertEqual(result[mode]['conditional']['Q_given_P']['gap'], 22)
            self.assertEqual(result[mode]['conditional']['P_given_Q']['above'], 22)
        negative = repeated([[.05, -.09, 0., .03]], [.05, -.05, 0., .03])
        row = negative['same_sign']
        self.assertEqual(row['conditional']['Q_given_P']['below'], 22)
        self.assertEqual(row['conditional_magnitude']['Q_given_P'], dict(smaller=0, larger=22))

    def test_unrestricted_and_direction_qualified_misses_remain_distinct(self):
        result = repeated([[.005, -.002, 0., .006], [-.002, .005, 0., .006]], [.005, .005, 0., .006])
        self.assertEqual(result['raw']['distance']['PQB']['hit'], 22)
        gated = result['same_sign']
        self.assertEqual(gated['distance']['PQ']['no_sign'], 22)
        self.assertIsNone(gated['distance']['PQ']['mean'])
        self.assertEqual(gated['marginal_both_without_joint'], 22)
        self.assertEqual(gated['marginal_both_no_joint_sign'], 22)
        self.assertEqual(gated['conditional']['Q_given_P']['no_target_sign'], 22)
        self.assertEqual(gated['conditional']['P_given_Q']['no_target_sign'], 22)

    def test_unchanged_zero_bin_and_basis_coordinate(self):
        result = repeated([[1.e-10, .02, 8., -.001]], [0., .02, -8., .002])
        self.assertEqual(result['raw']['distance']['PQB']['hit'], 22)
        gated = result['same_sign']
        self.assertEqual(gated['distance']['PQ']['hit'], 22)
        self.assertEqual(gated['distance']['PQB']['no_sign'], 22)
        signed_miss = repeated([[-1.e-10, .02, 0., .002]], [.005, .02, 0., .002])
        self.assertEqual(signed_miss['same_sign']['conditional']['Q_given_P']['no_anchor_sign'], 22)
        band_miss = repeated([[.04, .02, 0., .002]], [.005, .02, 0., .002])
        self.assertEqual(band_miss['same_sign']['conditional']['Q_given_P']['no_anchor_hit'], 22)

    def test_validates_roster_shape_and_suppresses_singleton_distances(self):
        target = np.tile([.05, .05, 0., .05], (22, 1))
        bad = block([[-.05, -.05, 0., -.05]])
        good = block([[.05, .05, 0., .05]])
        summary = evaluate([bad] * 21 + [good], target)['same_sign']['distance']['PQB']
        self.assertEqual(summary, dict(available=1, hit=1, outside=0, no_sign=21, mean=None, median=None))
        for rows, observed in (([good] * 21, target), ([good[:63]] + [good] * 21, target),
                               ([good] * 22, target[:, :3]), ([good + np.nan] * 22, target)):
            with self.subTest(shape=observed.shape, n=len(rows)), self.assertRaises(ValueError):
                evaluate(rows, observed)
