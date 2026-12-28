import unittest
from math import log
from pathlib import Path
from unittest.mock import patch

from scripts.lc_evidence import dispatch_cover_data as cover


def fixture(quantities, stock):
    plans = {}
    for month, q in quantities.items():
        prev = cover.inventory.shift(month)
        plans[month] = dict(reported=str(q), actual_half='0.5', prior=str(quantities.get(prev, 0)),
                            prior_half='0.5', plan_source=prev, report_source=month,
                            forecast=prev, release=month)
    stocks = {month: dict(mysteel=str(i), stock_url='fixture', stock_sha256='fixture')
              for month, i in stock.items()}
    return plans, stocks


class DispatchCoverDataTests(unittest.TestCase):
    def test_natural_month_and_common_lag_scale_preserve_the_excluded_month(self):
        quantities = dict(zip(('2025-01', '2025-02', '2025-03', '2025-04', '2025-05'),
                              (100, 120, 130, 150, 180), strict=True))
        plans, stocks = fixture(quantities, {'2025-04': 100, '2025-05': 110})
        row = cover._assemble(plans, stocks, ('2025-05',), {})['2025-05']
        self.assertEqual(row['q_lags'], (1., 130/150, 120/150, 100/150))
        self.assertEqual(row['q_lag_days'], (30, 31, 28, 31))
        self.assertEqual(row['q_lag_halves'], (0.5/150,) * 4)
        self.assertAlmostEqual(row['dlog_i'], log(110/100))
        self.assertAlmostEqual(row['dlog_q'], log(180/150))
        self.assertAlmostEqual(row['dlog_coverage']['ratio'], log(110/100) - log(180/150))
        self.assertAlmostEqual(row['dlog_coverage']['daily'], log(110/100) - log((180/31)/(150/30)))
        self.assertAlmostEqual(row['dlog_coverage']['trailing3'], log(110/100) - log((460/92)/(400/89)))
        self.assertAlmostEqual(row['dlog_coverage']['prior3'], log(110/100) - log((400/89)/(350/90)))
        self.assertIsNone(row['dlog_coverage']['use'])

    def test_incomplete_three_month_histories_remain_missing(self):
        plans, stocks = fixture({'2024-12': 100, '2025-01': 150}, {'2024-12': 100, '2025-01': 120})
        row = cover._assemble(plans, stocks, ('2025-01',), {})['2025-01']
        self.assertEqual(row['q_lags'], (1., None, None, None))
        self.assertEqual(row['q_lag_halves'], (0.005, None, None, None))
        self.assertIsNone(row['dlog_coverage']['trailing3'])
        self.assertIsNone(row['dlog_coverage']['prior3'])
        self.assertLess(row['dlog_i_bounds'][0], row['dlog_i'])
        self.assertGreater(row['dlog_q_bounds'][1], row['dlog_q'])

    def test_original_display_precision_is_enforced(self):
        plans, stocks = fixture({'2024-12': 100, '2025-01': 110}, {'2024-12': 100, '2025-01': 110})
        with self.assertRaisesRegex(ValueError, 'Rounded daily coverage'):
            cover._assemble(plans, stocks, ('2025-01',), {})

    def test_public_example_requires_all_four_daily_clocks(self):
        signs = dict(tonnes=1, **dict.fromkeys(cover.COVERAGE, -1))
        reported = dict(monthly={key: dict(n=1, all=cover.inventory.count([value]),
                                           when_tonnes_up=cover.inventory.count([value]))
                                 for key, value in signs.items()},
                        consensus=cover.inventory.consensus([signs]))
        cover._check({'2025-11': {'signs': signs}}, reported)
        with self.assertRaisesRegex(ValueError, 'Original rising-tonnage'):
            cover._check({'2025-10': {'signs': signs}}, reported)
        reported['monthly']['ratio']['n'] = 2
        with self.assertRaisesRegex(ValueError, 'monthly aggregate differs for ratio'):
            cover._check({'2025-11': {'signs': signs}}, reported)

    def test_rejects_disagreeing_signed_editions(self):
        with (patch.object(cover, '_catalogue'),
              patch.object(cover.rounding.signed, 'sources', side_effect=[({}, {}), ({'x': {}}, {})])):
            with self.assertRaisesRegex(ValueError, 'signed editions agree'):
                cover.load(Path('unused') / 'delivery')


if __name__ == '__main__':
    unittest.main()
