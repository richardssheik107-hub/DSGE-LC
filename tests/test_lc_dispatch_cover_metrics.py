from decimal import Decimal
import math
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_cover_metrics as cover
from scripts.lc_evidence import inventory_vintages as vintages


class CoverMetricsTests(unittest.TestCase):
    def test_direct_levels_match_the_vintage_clock(self):
        past = [Decimal('1'), Decimal('1.4'), Decimal('.8'), Decimal('1.02')]
        growth = np.log([.7, 1.1, 1.4])
        stock = np.log([.95, 1.05, 1.3])
        y = np.column_stack(([-.5, 0., .7], growth, stock, [.3, -.1, .001]))
        for day in ('2024-02', '2025-02', '2026-01'):
            with self.subTest(day=day):
                prev = vintages.shift(day)
                loads = cover.transform(day, past, y)
                self.assertEqual(tuple(loads), cover.COLS)
                for i, (g, s) in enumerate(zip(growth, stock, strict=True)):
                    output = {vintages.shift(day, -(k + 1)): float(x) for k, x in enumerate(past)}
                    output[day] = math.exp(g)
                    expected = [s - g, s + math.log(vintages.days(day) / (output[day] * vintages.days(prev)))]
                    for lag in (0, 1):
                        before, d_before = vintages.rolling(output, prev, lag)
                        after, d_after = vintages.rolling(output, day, lag)
                        expected.append(math.log(math.exp(s) * before * d_after / (after * d_before)))
                    np.testing.assert_allclose([v[i] for v in loads.values()], expected, atol=1.e-14, rtol=0.)

    def test_calendar_adjustment_can_reverse_the_monthly_direction(self):
        y = np.array([[0., 0., .08, 0.]])
        leap = cover.transform('2024-02', [1., 1., 1., 1.], y)
        normal = cover.transform('2025-02', [1., 1., 1., 1.], y)
        self.assertGreater(normal['monthly'][0], 0.)
        self.assertGreater(leap['daily'][0], 0.)
        self.assertLess(normal['daily'][0], 0.)
        self.assertAlmostEqual(leap['rolling3'][0], .08 + math.log(91 / 92))
        self.assertAlmostEqual(normal['rolling3'][0], .08 + math.log(90 / 92))
        self.assertAlmostEqual(normal['lagged3'][0], .08 + math.log(92 / 92))

    def test_old_calendar_gaps_do_not_replace_required_lags(self):
        y = np.array([[0., .02, .01, 0.]])
        baseline = cover.transform('2025-06', [1., 1.1, 1.2, 1.3], y)
        for past, available in (([1., 1.1, 1.2, None], cover.COLS[:3]),
                                ([1., 1.1, None, 1.3], cover.COLS[:2]),
                                ([1., None, 1.2, 1.3], cover.COLS[:2]),
                                ([1., None, None, None], cover.COLS[:2])):
            result = cover.transform('2025-06', past, y)
            self.assertEqual(tuple(k for k, v in result.items() if v is not None), available)
            for k in available:
                np.testing.assert_array_equal(result[k], baseline[k])

    def test_preserves_discrete_branch_intensity(self):
        y = np.array([[0., math.log(.5), .02, 0.], [0., 0., .02, 0.], [0., math.log(2.), .02, 0.]])
        result = cover.transform('2025-07', [1., 1., 1., 1.], y)
        for key in ('monthly', 'daily', 'rolling3'):
            self.assertTrue((np.diff(result[key]) < 0.).all())
        self.assertTrue((np.abs(np.diff(result['rolling3'])) < np.abs(np.diff(result['daily']))).all())
        self.assertTrue((np.diff(result['lagged3']) == 0.).all())
        beyond_exp = cover.transform('2025-07', [1., 1., 1., 1.],
                                     [[0., -1000., 0., 0.], [0., 1000., 0., 0.]])
        self.assertTrue(np.isfinite(beyond_exp['rolling3']).all())
        self.assertGreater(beyond_exp['rolling3'][0], 0.)
        self.assertLess(beyond_exp['rolling3'][1], 0.)

    def test_real_positive_history_and_finite_shape_required(self):
        past = [1., 1., 1., 1.]
        y = np.zeros((1, 4))
        for day, h, rows in (
            ('2025-2', past, y), ('2025-13', past, y), ('0000-02', past, y),
            ('2025-02', past[:3], y), ('2025-02', [None, 1., 1., 1.], y),
            ('2025-02', [1.1, 1., 1., 1.], y), ('2025-02', [1., 0., 1., 1.], y),
            ('2025-02', [1., np.nan, 1., 1.], y), ('2025-02', [True, 1., 1., 1.], y),
            ('2025-02', [1., '1', 1., 1.], y), ('2025-02', past, y[:, :3]),
            ('2025-02', past, y + np.nan), ('2025-02', past, y[:0]),
        ):
            with self.subTest(day=day, past=h, shape=rows.shape), self.assertRaises(ValueError):
                cover.transform(day, h, rows)
