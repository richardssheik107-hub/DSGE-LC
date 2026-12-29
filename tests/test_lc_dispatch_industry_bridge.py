from datetime import datetime
from math import log
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from scripts.lc_evidence import dispatch_industry_bridge as bridge


class IndustryBridgeTests(unittest.TestCase):
    def test_target_gap_preserves_the_natural_predecessor(self):
        self.assertEqual(len(bridge.DAYS),13)
        self.assertNotIn('2025-04',bridge.DAYS)
        self.assertEqual(bridge._previous('2025-05'),'2025-04')

    def test_source_switch_keeps_dates_contract_and_deflator(self):
        prior = dict(day='2025-04-15',contract='LC2505',spot='100',cpi='1.0')
        current = dict(day='2025-05-16',contract='LC2506',spot='110',close='111',cpi='1.02')
        a, b = dict(p=98.,cpi=1.), dict(p=113.,cpi=1.02)
        dated = {'2025-04-15':101., '2025-05-16':106.}
        levels, rates = bridge._price_pair(prior,current,a,b,dated,[21,20],[102.,105.])
        self.assertAlmostEqual(rates['dongwu_day10'],log(1.10)-log(1.02))
        self.assertAlmostEqual(rates['smm_day10'],log(106./101.)-log(1.02))
        self.assertAlmostEqual(rates['smm_month'],log(113./98.)-log(1.02))
        self.assertAlmostEqual(levels['b_smm_same_day'],log(111./106.))
        self.assertEqual(levels['contract'],'LC2506')
        dated.pop('2025-04-15')
        _, missing = bridge._price_pair(prior,current,a,b,dated,[21,20],[102.,105.])
        self.assertIsNone(missing['smm_day10'])
        self.assertIsNotNone(missing['smm_month'])

    def test_smm_date_keys_match_market_days_for_excel_datetime_cells(self):
        book = MagicMock()
        sheet = book.__getitem__.return_value
        sheet.__getitem__.return_value = SimpleNamespace(value='碳酸锂（99.5%电池级/国产,元/吨）')
        sheet.iter_rows.return_value = [
            (None, datetime(2025,5,16), 102.), (None, '2025-05-17', 106.),
            (None, datetime(2026,1,1), 107.),
        ]
        meta = bridge.read(bridge.archive.CORE)['sources']['smm']
        with patch.object(bridge.workbooks, 'load_source', return_value=(book, meta)):
            quotes, means, counts, _ = bridge._smm_daily()
        self.assertEqual(quotes, {'2025-05-16':102., '2025-05-17':106.})
        self.assertEqual(means, {'2025-05':104.})
        self.assertEqual(counts, {'2025-05':2})
        book.close.assert_called_once()

    def test_report_revision_prevents_pure_route_comparison(self):
        previous = dict(report='alpha', issue='2025-06-01', sha256='one',page=7)
        self.assertTrue(bridge._same_report(previous,dict(previous)))
        self.assertFalse(bridge._same_report(previous,dict(previous,sha256='two')))
        self.assertFalse(bridge._same_report(None,previous))

    def test_published_growth_base_propagates_rounding_on_both_inputs(self):
        lo, hi = bridge._quantity_before_percent(110.,1.,10.,1.)
        self.assertAlmostEqual(lo,109./1.11)
        self.assertAlmostEqual(hi,111./1.09)
        with self.assertRaisesRegex(ValueError,'published-rate interval'):
            bridge._quantity_before_percent(110.,1.,-100.,1.)

    def test_old_sample_replacement_preserves_prior_and_missing_plan_rate(self):
        prior = dict(sha256='old',url='prior',time='2024-11-03',actual=(100.,.5),
                     next_plan=(105.,.5),next_text='',old=None)
        current = dict(sha256='new',url='current',time='2024-12-03',actual=(110.,.5),
                       actual_text='',old=(106.,.5))
        plan = dict(plan_time=prior['time'],plan_url='prior',prior='100',plan='105',plan_half='.5')
        rate = dict(actual_pct='10',actual_half_pp='.1',planned_pct='',plan_half_pp='',
                    level_rate_compatible='True',plan_rate_compatible='')
        detail, changes = bridge._steel_pair(prior,current,plan,rate)
        self.assertIsNone(detail['implicit_previous_from_plan'])
        self.assertFalse(detail['one_publication'])
        self.assertTrue(detail['target_expanded'])
        self.assertAlmostEqual(changes['steel_total'],log(110./100.))
        self.assertAlmostEqual(changes['steel_old_sample'],log(106./100.))

    def test_aggregate_preserves_missing_and_near_zero(self):
        keys=set().union(*[set(pair) for pair in bridge.COMPARE.values()])
        month = dict.fromkeys(keys)
        a = dict(month,dongwu_day10=-.1,smm_day10=.1)
        b = dict(month,dongwu_day10=1.e-13,smm_day10=.1)
        actual = bridge._counts({'first':{'changes':a},'second':{'changes':b},
                                 'third':{'changes':month}})
        self.assertEqual(actual['same_day_dongwu_to_smm_workbook'],
                         dict(paired=2,missing=1,sign_disagreements=2,opposite_signs=1))


if __name__ == '__main__':
    unittest.main()
