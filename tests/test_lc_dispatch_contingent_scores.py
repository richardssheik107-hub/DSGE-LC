import json
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_contingent_scores as contingent


def matched():
    truth = np.tile([.0625, .09375, .03125, .015625], (22, 1))
    truth[11:, 2] = -.03125
    # The March 2026 target is the only three-letter history in the signed panel.
    sizes = [512 if k == 18 else 64 for k in range(22)]
    samples = [np.tile(row, (size, 1)) for size, row in zip(sizes, truth, strict=True)]
    return truth, samples


class ContingentScoreTests(unittest.TestCase):
    def test_complete_identical_panels_are_json_ready(self):
        truth, blocks = matched()
        score = contingent.score(truth, blocks)
        json.dumps(score, allow_nan=False)
        self.assertEqual(score, dict(direction=[22] * 4, joint_sign=22, joint_close=22, rmse=[0.] * 4,
                                     build_hits=11, branch_joint_close=dict(support=22, mass=1.),
                                     max_builds=11, calendar_max_builds=11,
                                     calendar_at_least_11=1., calendar_all_build_dates=1.,
                                     covariance=dict(between=0., within=0., independent=0., calendar=0.)))

    def test_condition_mean_and_same_branch_support_are_distinct(self):
        truth, blocks = matched()
        for date in (0, 18):
            blocks[date][1:, 0] += .03125
        # A match at the date mean need not occur on any branch.
        blocks[1][:32, 0] -= .03125
        blocks[1][32:, 0] += .03125
        # Separate single-axis matches cannot be combined into a joint hit.
        blocks[2][:32, 0] += .03125
        blocks[2][32:, 1] += .03125
        result = contingent.score(truth, blocks)
        self.assertEqual(result['direction'], [22] * 4)
        self.assertEqual(result['joint_sign'], 22)
        self.assertEqual(result['joint_close'], 19)
        self.assertEqual(result['branch_joint_close']['support'], 20)
        self.assertEqual(result['branch_joint_close']['mass'], (18. + 1 / 64 + 1 / 512) / 22)
        means = np.array([row.mean(0) for row in blocks])
        np.testing.assert_allclose(result['rmse'], np.sqrt(np.square(means - truth).sum(0) / 22), rtol=0, atol=1.e-15)

    def test_shared_overlap_changes_covariance_mean_and_maximum_build_count(self):
        truth, blocks = matched()
        for row in blocks:
            row[:, :2] = 0.
            row[:, 2] = -.03125
        target_letter = (np.arange(64) % 8) >= 4
        opening_letter = (np.arange(64) // 8) >= 4
        for j, hi in enumerate((target_letter, opening_letter)):
            blocks[j][:, :2] = np.where(hi[:, None], .25, -.25)
            blocks[j][:, 2] = np.where(hi == (j == 0), .03125, -.03125)
        result = contingent.score(truth, blocks)
        self.assertEqual(result['max_builds'], 2)
        self.assertEqual(result['calendar_max_builds'], 1)
        self.assertEqual(result['calendar_at_least_11'], 0.)
        self.assertEqual(result['build_hits'], 0)
        moments = result['covariance']
        self.assertEqual(moments['between'], 0.)
        self.assertAlmostEqual(moments['within'], 2 * .25**2 / 22)
        self.assertAlmostEqual(moments['independent'], (1. - 1. / 22) * moments['within'])
        self.assertAlmostEqual(moments['calendar'], moments['independent'] - 2 * .25**2 / 22**2)

    def test_zero_direction_band_is_closed_and_build_hits_use_observed_dates(self):
        truth, blocks = matched()
        truth[15, 2] = contingent.EPS
        blocks[15][:, 2] = 0.
        blocks[0][:, 2] = 0.
        blocks[13][:, 2] = .03125
        result = contingent.score(truth, blocks)
        self.assertEqual(result['direction'], [22, 22, 20, 22])
        self.assertEqual(result['joint_sign'], 20)
        self.assertEqual(result['build_hits'], 10)
        self.assertEqual(result['calendar_all_build_dates'], 0.)
        self.assertEqual(result['calendar_at_least_11'], 1.)
        self.assertEqual(result['max_builds'], 11)

    def test_invalid_or_incomplete_panels_are_rejected(self):
        truth, blocks = matched()
        for actual, samples in ((truth[:-1], blocks), (truth, blocks[:-1]),
                                (truth, [blocks[0][:-1], *blocks[1:]]), (truth, [blocks[0] + np.nan, *blocks[1:]]),
                                (np.zeros_like(truth), blocks)):
            with self.subTest(shape=actual.shape, n=len(samples)), self.assertRaises(ValueError):
                contingent.score(actual, samples)
