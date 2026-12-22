"""Finite-window checks without private inputs."""
from copy import deepcopy
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_sampling as ds
from scripts.lc_evidence.record import read


class DispatchSamplingTest(unittest.TestCase):
    @staticmethod
    def kernel():
        rng = np.random.default_rng(43)
        h = rng.normal(size=(27, 69, 3, 3))
        h[1:, :, 2] = h[:-1, :, 0]
        return h

    def test_statistics_match_individual_windows(self):
        rng = np.random.default_rng(44)
        paths = rng.normal(size=(7, 27, 3)) * [1., 2., 3.] + [9., -1., 3.]
        actual = ds.statistics(ds.covariance(paths))
        for x, row in zip(paths, actual):
            r = np.corrcoef(x.T)
            expected = [r[0, 1], x[:, 0].std() / x[:, 1].std(), r[0, 2], r[2, 1]]
            np.testing.assert_allclose(row, expected, atol=1e-12)

    def test_no_silent_discard_of_constant_windows(self):
        x = np.zeros((2, 27, 3))
        x[0] = np.arange(27)[:, None]
        with self.assertRaisesRegex(ValueError, 'Undefined statistic'):
            ds.statistics(ds.covariance(x))

    def test_four_signs_direct_summation_and_batch_invariance(self):
        h = self.kernel()
        m = ds.projection(h)
        np.testing.assert_array_equal(m[3::4], 0.)
        eps = 2 * np.random.Generator(np.random.PCG64(98)).integers(
            0, 2, size=(16, 69, 4), dtype=np.int8) - 1
        x = np.einsum('tdik,ndk->nti', h, eps[:, :, :3])
        reference = np.array([np.cov(row.T) for row in x])
        for batch in [4, 16]:
            np.testing.assert_allclose(ds.simulate(m, 98, 16, batch), reference, atol=1e-11)
        h[2, 0, 2, 0] += 1.
        with self.assertRaisesRegex(ValueError, 'Timing'):
            ds.projection(h)

    def test_inclusive_thresholds_and_strict_sign(self):
        v = ds.summarize(np.array([-2., 0., 1., 1., 3.]), [1., 4.])
        self.assertEqual(v['ge'], [3, 0])
        self.assertEqual(v['positive'], 3)
        self.assertEqual(v['quantiles'][1], 1.)

    def test_public_range_and_sign_checks(self):
        audit = ds.validate(read(ds.OUT))
        case = audit['plan']['names'][0]
        for key, value in [('positive', -1), ('quantiles', [0., 1., 0.]), ('ge', [-1, 1])]:
            wrong = deepcopy(audit)
            wrong['cases'][case]['windows']['pq'][key] = value
            with self.assertRaises(ValueError):
                ds.validate(wrong)


if __name__ == '__main__':
    unittest.main()
