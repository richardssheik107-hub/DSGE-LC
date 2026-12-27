import json
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_distribution_score as distributions


def atoms(v, n=64):
    return np.repeat(np.stack([-v, v]), n//2, axis=0)


class DistributionScoreTests(unittest.TestCase):
    def test_two_atoms_energy_and_marginals_with_equal_dates(self):
        v = np.array([1., 2., 2., 4.])
        actual = np.broadcast_to(v, (22, 4))
        samples = [atoms(v), *[np.broadcast_to(v, (512, 4))]*21]
        got = distributions.score(samples, actual)
        # The four-axis distance from zero is five. The two-atom law on
        # the first date gives half the point score with the exact double sum.
        point = np.array([5., 1., 2., 2., 4.])
        np.testing.assert_allclose(got['distribution'], point/44, atol=1.e-15, rtol=0.)
        np.testing.assert_allclose(got['mean'], point/22, atol=1.e-15, rtol=0.)
        np.testing.assert_allclose(got['zero'], point, atol=1.e-15, rtol=0.)
        self.assertEqual(got['beats_mean'], [1]*5)
        self.assertEqual(got['beats_zero'], [22]*5)
        self.assertEqual(json.loads(json.dumps(got, allow_nan=False)), got)

    def test_asymmetric_distribution_matches_independent_explicit_double_sum(self):
        points = np.array([[.25, -.5, 0., 1.], [1., .75, -.5, -.25], [0., 0., 1., .25]])
        x = np.repeat(points, [15, 32, 17], axis=0)[::-1]
        y = np.array([.875, .25, 0., -.5])
        errors = x-y
        differences = x[:, None] - x[None, :]
        expected = np.r_[np.linalg.norm(errors, axis=1).mean() - .5*np.linalg.norm(differences, axis=2).mean(),
                         np.abs(errors).mean(axis=0) - .5*np.abs(differences).mean(axis=(0, 1))]
        result = distributions.score([x]*22, np.broadcast_to(y, (22, 4)))
        np.testing.assert_allclose(result['distribution'], expected, atol=1.e-15, rtol=0.)
        np.testing.assert_allclose(result['mean'], np.r_[np.linalg.norm(x.mean(axis=0)-y),
                                                       np.abs(x.mean(axis=0)-y)], atol=1.e-15, rtol=0.)

    def test_wins_are_strict_per_date_and_per_score(self):
        y = np.zeros((22, 4))
        y[0, 0] = 2.e-10        # Improvement exactly at the threshold.
        y[1, 1] = 2.001e-10     # Improvement just above the threshold.
        y[2, 2] = 1.999e-10     # Improvement just below the threshold.
        got = distributions.score([atoms(v) for v in y], y)
        self.assertEqual(got['beats_mean'], [1, 0, 1, 0, 0])
        self.assertEqual(got['beats_zero'], [1, 0, 1, 0, 0])

    def test_common_offset_and_large_distances_do_not_distort_core_scores(self):
        v = np.array([1., 2., 2., 4.])
        large = atoms(v)*1.e200
        offset = 2.**42
        translated = distributions.score([atoms(v)+offset]*22, np.broadcast_to(v+offset, (22, 4)))
        expanded = distributions.score([large]*22, np.broadcast_to(v*1.e200, (22, 4)))
        expected = np.array([2.5, .5, 1., 1., 2.])
        np.testing.assert_allclose(translated['distribution'], expected, atol=1.e-15, rtol=0.)
        np.testing.assert_allclose(np.array(expanded['distribution'])/1.e200, expected,
                                   atol=1.e-15, rtol=0.)

    def test_rejects_incomplete_or_nonfinite_branch_panels(self):
        actual = np.zeros((22, 4))
        samples = [np.zeros((64, 4)) for _ in range(22)]
        with self.assertRaisesRegex(ValueError, '22-date window'):
            distributions.score(samples[:-1], actual)
        samples[0] = np.zeros((63, 4))
        with self.assertRaisesRegex(ValueError, '64- or 512-branch'):
            distributions.score(samples, actual)
        samples[0] = np.full((64, 4), np.inf)
        with self.assertRaisesRegex(ValueError, '64- or 512-branch'):
            distributions.score(samples, actual)
