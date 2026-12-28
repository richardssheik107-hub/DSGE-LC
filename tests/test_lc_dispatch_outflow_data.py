import unittest
from itertools import product
from pathlib import Path
from unittest.mock import call, patch

import numpy as np

from scripts.lc_evidence import dispatch_outflow_data as outflow


DAYS = tuple(outflow.survey.prior.market.DATES)
BASE = Path('synthetic-study') / 'delivery'


def fixture():
    quantities = {day: (100. + j, 1.) for j, day in enumerate(DAYS)}
    stocks = {day: (60. + 4. * (j % 2), .5) for j, day in enumerate(DAYS)}
    for day in DAYS:
        prev = outflow.rounding._previous(day)
        quantities.setdefault(prev, (99., 1.))
        stocks.setdefault(prev, (61., .5))
    levels = {}
    for day in DAYS:
        prev = outflow.rounding._previous(day)
        levels[day] = (*quantities[prev], *quantities[day], *stocks[prev], *stocks[day])
    prev_q, q, prev_stock, stock = np.asarray(list(levels.values()))[:, ::2].T
    truth = np.zeros((len(DAYS), 4))
    truth[:, 1] = np.log(q / prev_q)
    truth[:, 2] = np.log(stock / prev_stock)
    survey_balance = np.column_stack(((stock - prev_stock) / prev_q, (q - stock + prev_stock) / prev_q))
    return levels, truth, survey_balance


class DispatchOutflowDataTests(unittest.TestCase):
    def test_corner_bounds_when_stock_increases_decreases_or_is_unresolved(self):
        levels = np.array([[90., 6., 100., 10., 80., 2., end, 1.] for end in (86., 74., 80.)])
        ratios = outflow._bounds(levels)
        for i, (old_q, h_old_q, q, h_q, start, h_start, end, h_end) in enumerate(levels):
            pairs = [(old_q - h_old_q, old_q + h_old_q), (q - h_q, q + h_q),
                     (start - h_start, start + h_start), (end - h_end, end + h_end)]
            corners = np.array([[(b - d + c) / b, (b - d + c) / a] for a, b, c, d in product(*pairs)])
            for j, (key, divisor) in enumerate((('current', q), ('prior', old_q))):
                expected = ((q - end + start) / divisor, corners[:, j].min(), corners[:, j].max())
                np.testing.assert_allclose(ratios[key][i], expected, rtol=0., atol=1.e-15)
        # The current-Q bound cannot combine the low output numerator with the high Q denominator.
        self.assertAlmostEqual(ratios['current'][0, 1], .9)
        self.assertAlmostEqual(ratios['prior'][0, 1], 81. / 96.)

    def test_reads_both_signed_editions_and_checks_independent_balance(self):
        levels, truth, independent = fixture()
        with patch.object(outflow.rounding, 'levels', side_effect=[levels, dict(levels)]) as read_levels, \
             patch.object(outflow.survey, '_survey', return_value=independent) as check:
            result = outflow.observed(BASE, truth, iter(DAYS))
        self.assertEqual(read_levels.call_args_list, [call(BASE.parent, e, DAYS) for e in ('A', 'B')])
        self.assertEqual(check.call_args.args[0], BASE)
        np.testing.assert_array_equal(check.call_args.args[1], truth)
        self.assertEqual({k: v.shape for k, v in result.items()}, {'current': (22, 3), 'prior': (22, 3)})
        np.testing.assert_allclose(result['prior'][:, 0], independent[:, 1])
        np.testing.assert_allclose(result['current'][:, 0], independent[:, 1] / np.exp(truth[:, 1]))

    def test_rejects_bad_calendar_edition_mismatch_and_bad_survey_balance(self):
        levels, truth, independent = fixture()
        with patch.object(outflow.rounding, 'levels') as unused:
            with self.assertRaisesRegex(ValueError, 'ordered 22-date roster'):
                outflow.observed(BASE, truth, DAYS[::-1])
            unused.assert_not_called()

        day = DAYS[0]
        shifted_precision = dict(levels)
        shifted_precision[day] = (*levels[day][:-1], 1.)
        with patch.object(outflow.rounding, 'levels', side_effect=[levels, shifted_precision]):
            with self.assertRaisesRegex(ValueError, 'levels and half-steps in A and B'):
                outflow.observed(BASE, truth, DAYS)

        with patch.object(outflow.rounding, 'levels', return_value=levels), \
             patch.object(outflow.survey, '_survey', return_value=independent + .01):
            with self.assertRaisesRegex(ValueError, 'reconcile to the #661 survey'):
                outflow.observed(BASE, truth, DAYS)

    def test_rejects_invalid_printed_intervals(self):
        for column, value in ((0, 1.), (2, np.inf), (3, 0.), (5, -1.), (7, np.nan)):
            row = np.array([[90., 6., 100., 10., 80., 2., 86., 1.]])
            row[0, column] = value
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, 'levels and printed half-steps'):
                outflow._bounds(row)


if __name__ == '__main__':
    unittest.main()
