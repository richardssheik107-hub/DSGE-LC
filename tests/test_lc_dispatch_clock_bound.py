import json
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_clock_bound as scope


class ClockBoundTests(unittest.TestCase):
    def test_collapsed_rectangles_give_population_covariance(self):
        cells = np.zeros((22, 2, 2, 4))
        p = np.arange(22.)
        cells[:, :, :, 0] = p[:, None, None]
        cells[:, :, :, 1] = 3.*p[:, None, None]
        cells[:, :, :, 2] = (p-10.5)[:, None, None]
        cells[:, :, :, 3] = -25.*p[:, None, None]
        got = scope.check(cells, p-10.5)
        self.assertEqual(set(got), {'opening', 'target', 'joint'})
        self.assertEqual(json.loads(json.dumps(got, allow_nan=False)), got)
        for mode, row in got.items():
            self.assertEqual(set(row), {'lower', 'upper', 'witness', 'build_possible'})
            self.assertEqual(row['build_possible'], 11)
            self.assertEqual(row['lower'], 120.75)
            self.assertEqual(row['upper'], 120.75)
            self.assertEqual(row['witness'], [120.75]*(4 if mode == 'joint' else 2))

    def test_witness_order_and_equal_weights_at_the_sign_cutoff(self):
        cells = np.zeros((22, 2, 2, 4))
        orientation = np.array([-1., 1.])
        direction = np.r_[1., -1., np.zeros(20)]
        spot = np.r_[.1, -.2, 1.e-10, -1.e-10, np.zeros(18)]
        cells[:, :, :, 0] = orientation[:, None] + 3.*orientation[None, :]
        cells[:, :, :, 1] = (2.*direction[:, None, None] + 2.*orientation[:, None]
                            + 4.*orientation[None, :])
        got = scope.check(cells, spot)
        # The observed direction has population variance 1/11. For example,
        # the (aligned, reversed) joint witness has price -2*d and output 0*d.
        for mode, numerators in {'opening': [4., 0.], 'target': [18., 6.],
                                 'joint': [32., 0., 8., 16.]}.items():
            row = got[mode]
            np.testing.assert_allclose(row['witness'], np.array(numerators)/11., atol=1.e-13, rtol=0.)
            self.assertTrue(all(row['lower'] <= x <= row['upper'] for x in row['witness']))

    def test_rectangle_can_allow_impossible_price_and_output_combinations(self):
        cells = np.zeros((22, 2, 2, 4))
        cells[0, 0, :, :2] = -1.
        cells[0, 1, :, :2] = 1.
        spot = np.r_[1., np.zeros(21)]
        got = scope.check(cells, spot)
        # Only 21 unordered pairs contribute. Every actual cell has P=Q,
        # while the outer rectangle also allows opposite price/output signs.
        endpoint = 21./22**2
        for timing in ('opening', 'joint'):
            self.assertEqual(got[timing]['lower'], -endpoint)
            self.assertEqual(got[timing]['upper'], endpoint)
            np.testing.assert_allclose(got[timing]['witness'], endpoint, atol=1.e-15, rtol=0.)
        self.assertEqual(got['target']['lower'], 0.)
        self.assertEqual(got['target']['upper'], 0.)

    def test_stock_build_counts_are_specific_to_each_hull(self):
        cells = np.zeros((22, 2, 2, 4))
        cells[0, :, :, 2] = [[1., -2.], [-2., -2.]]
        cells[1, :, :, 2] = [[-1., -1.], [1., 1.]]
        cells[2, :, :, 2] = 1.e-10
        cells[3, :, :, 2] = 1.01e-10
        got = scope.check(cells, np.zeros(22))
        self.assertEqual([got[k]['build_possible'] for k in ('opening', 'target', 'joint')], [2, 1, 3])

    def test_rejects_incomplete_or_nonreal_inputs(self):
        cells, spot = np.zeros((22, 2, 2, 4)), np.zeros(22)
        for a, b in ((cells[:-1], spot), (cells, spot[:, None]), (cells.astype(complex), spot)):
            with self.subTest(shape=a.shape, dtype=a.dtype), self.assertRaisesRegex(ValueError, 'Complete real'):
                scope.check(a, b)
        spot[-1] = np.nan
        with self.assertRaisesRegex(ValueError, 'Complete real'):
            scope.check(cells, spot)
