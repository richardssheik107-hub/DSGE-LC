import unittest

import numpy as np

from scripts.lc_evidence import delivery_covariance as study


class DeliveryCovarianceTests(unittest.TestCase):
    def test_dates_parents_and_innovations_are_distinct(self):
        signs = study.SIGNS[:, 0]
        offsets = np.array([-1., 1.])
        items = []
        for date in (-2., 2.):
            p = date + offsets[:, None] + signs
            q = 3.*date - 2.*offsets[:, None] + 4.*signs
            cells = np.stack((p, q), axis=2)
            items.append((cells, {'raw': np.full((2, 8), 1./16.)}))
        means, total, detail = study.decompose(items, 'raw')
        np.testing.assert_allclose(means, [[-2., -6.], [2., 6.]])
        self.assertEqual(detail['dates'][0, 1], 12.)
        self.assertEqual(detail['parents'][0, 1], -2.)
        self.assertEqual(detail['innovations'][0, 1], 4.)
        self.assertEqual(detail['factor_1'][0, 1], 4.)
        self.assertEqual(total[0, 1], 14.)

    def test_kernel_covariance_matches_joint_weighting(self):
        items = []
        for index, offset in enumerate([0., 2., 5.]):
            x = np.arange(16.).reshape(2, 8) + offset
            z = np.stack((x, x**2 - offset), axis=2)
            w = np.arange(1., 17.).reshape(2, 8) + index
            items.append((z, {'kernel': w / w.sum()}))
        _, actual, parts = study.decompose(items, 'kernel')
        points = np.vstack([z.reshape(16, 2) for z, _ in items])
        mass = np.concatenate([laws['kernel'].ravel()/3. for _, laws in items])
        expected = np.cov(points.T, ddof=0, aweights=mass)
        np.testing.assert_allclose(actual, expected)
        self.assertEqual(set(parts), {'dates', 'parents', 'innovations'})

    def test_scale_projection_does_not_destroy_accounting(self):
        trend = np.arange(5.)
        plan = trend + [0., 0., 1., 0., 0.]
        execution = np.array([1., 0., 2., 0., 1.])
        z = np.column_stack((plan+execution, plan, execution))
        adjusted = study.separate_scale(z, trend)
        np.testing.assert_allclose(adjusted[:, 0], adjusted[:, 1]+adjusted[:, 2])
        self.assertLess(np.std(adjusted[:, 0]), np.std(z[:, 0]))

    def test_linked_delete_keeps_calendar_gaps_explicit(self):
        dates = ['2024-08', '2024-09', '2024-11']
        np.testing.assert_array_equal(study.linked_masks(dates),
                                      [[False, True, True], [False, False, True],
                                       [True, False, True], [True, True, False], [True, True, False]])


if __name__ == '__main__':
    unittest.main()
