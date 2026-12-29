from datetime import date
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_forecast_inputs as inputs


def day(value):
    return date.fromisoformat(value)


class DispatchForecastInputTests(unittest.TestCase):
    def test_cutoff_is_strict_and_lag_counts_natural_months(self):
        dates = ('2025-01', '2025-02', '2025-04', '2025-05')
        records = {
            '2025-01': dict(cutoff=day('2025-01-05'), actual=(day('2025-04-02'),) * 4),
            '2025-02': dict(cutoff=day('2025-02-04'), actual=(day('2025-03-08'),) * 4),
            '2025-04': dict(cutoff=day('2025-04-02'), actual=(day('2025-04-03'),) * 4),
            '2025-05': dict(cutoff=day('2025-05-05'), actual=(day('2025-05-06'),) * 4),
        }
        result = inputs._eligibility(dates, records, 'cutoff', 'actual')
        expected = np.array([[False, False, False, False],
                             [False, False, False, False],
                             [False, True, False, False],
                             [True, True, False, False]])
        np.testing.assert_array_equal(result, expected)

    def test_unknown_component_remains_absent_in_strict_mask(self):
        dates = ('2026-01', '2026-03')
        records = {
            dates[0]: dict(cutoff=day('2026-01-02'), month_start=day('2026-01-01'),
                           actual=(day('2026-02-04'), day('2026-02-04'), None, day('2026-01-14')),
                           actual_upper=(day('2026-02-04'), day('2026-02-04'),
                                         day('2026-03-03'), day('2026-01-14'))),
            dates[1]: dict(cutoff=day('2026-03-04'), month_start=day('2026-03-01'),
                           actual=(None,)*4, actual_upper=(None,)*4),
        }
        self.assertFalse(inputs._eligibility(dates, records, 'cutoff', 'actual')[1, 0])
        self.assertTrue(inputs._eligibility(dates, records, 'cutoff', 'actual_upper')[1, 0])
        self.assertFalse(inputs._eligibility(dates, records, 'month_start', 'actual_upper')[1, 0])

    def test_clocks_use_both_endpoints_and_never_backdate_confirmed_availability(self):
        d = '2026-01'
        core = {
            '2025-12': dict(day='2025-12-15', cpi_release='2026-01-09',
                            stock_release='2026-01-07', conservative_day='2026-01-10'),
            d: dict(day='2026-01-16', cpi_release='2026-02-09',
                    stock_release='2026-02-05', conservative_day='2026-02-06'),
        }
        plans = {d: dict(plan_time='2026-01-07', release='2026-02-04')}
        printed = dict(previous_stock=day('2026-01-07'), target_stock=day('2026-02-05'),
                       target_announcement=day('2026-01-07'), realized_steel=day('2026-02-04'))
        safe = dict(printed, opening_stock=day('2025-12-02'), previous_stock=None,
                    target_announcement=day('2026-01-17'), realized_steel=day('2026-02-12'))
        timings = {d: dict(printed=printed, safe=safe, d0=day('2025-12-15'), score=day('2026-01-16'))}
        with patch.object(inputs, 'DAYS', (d,)):
            row = inputs._clocks(core, plans, timings)[d]
        self.assertEqual(row['actual'], (day('2026-02-09'), day('2026-02-12'), None, day('2026-01-16')))
        self.assertEqual(row['actual_upper'][2], day('2026-02-06'))
        self.assertEqual(row['actual_upper'][1], day('2026-02-12'))
        self.assertEqual(row['cutoff'], day('2026-01-16'))

    def test_market_inputs_use_the_same_quote_and_production_denominator(self):
        old, current = '2025-04', '2025-05'
        core = {old: dict(source_p='book', contract='LC2505', spot=50., close=49., cpi=1.1, mysteel=7.),
                current: dict(source_p='book', day='2025-05-16', contract='LC2506',
                              spot=53., close=54., cpi=1.2, mysteel=8.)}
        plans = {old: dict(release='2025-05-02', url='prior', actual=100., half=.5),
                 current: dict(plan_time='2025-05-02', plan_url='prior', prior=100.,
                               actual=105., half=.5, plan=103., plan_half=1.)}
        actual = np.log([53/50, 1.05, 8/7, 54/53])
        actual[0] -= np.log(1.2/1.1)
        target = dict(deadline='2025-05-02', price_day='2025-05-16',
                      dp=actual[0], dq_steel_printed=actual[1], dq_steel_may_adjusted=actual[1],
                      di=actual[2], basis=actual[3], plan_log=np.log(1.03))
        panel = dict(g=np.log(1.03), prev=np.log(49/50))
        levels = (100., .5, 105., .5, 7., .5, 8., .5)
        y, w, q = inputs._published_row(current, core, plans, {current: target}, levels, panel)
        np.testing.assert_allclose(y, actual)
        np.testing.assert_allclose(w, [np.log(.98), np.log(1.03), 0., 0.])
        self.assertEqual(q, (100., 105., 103., .5, .5, 1.))
        plans[current]['prior'] = 101.
        with self.assertRaisesRegex(ValueError, 'prior realization'):
            inputs._published_row(current, core, plans, {current: target}, levels, panel)


if __name__ == '__main__':
    unittest.main()
