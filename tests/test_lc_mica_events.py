"""Portable calendar, scope and balance tests for the 65e mica evidence."""
import unittest

from scripts.lc_evidence import mica_events as m


class MicaEvents(unittest.TestCase):
    def test_rank_selection_not_route_peak_or_daily_output(self):
        info = m.read(m.calendar.OUT)
        self.assertEqual(set(sum(m.selection(info).values(), [])), set(m.MONTHS))
        case = info['cases']['average']['top']
        case['monthly']['now'] = case['daily']['now']
        with self.assertRaisesRegex(ValueError, 'selection'):
            m.selection(info)

    def test_disclosure_vs_conversation_and_retrospective_dates(self):
        src = m.read(m.REF)['sources']
        events = m.timeline(src)
        april = {r['source']: r for r in events if r['month'] == '2024-04'}
        self.assertEqual(april['yx0430.pdf']['release'], '2024-05-04')
        self.assertFalse(april['yx0430.pdf']['by_end'])
        self.assertTrue(april['yx240430.pdf']['by_end'])
        self.assertFalse(april['jh1001.pdf']['by_end'])
        self.assertEqual(april['jh1001.pdf']['kind'], 'plan')
        src['yx0430.pdf']['date_bjt'] = '2024-04-30'
        with self.assertRaisesRegex(ValueError, 'Disclosure date'):
            m.timeline(src)

    def test_industry_series_cannot_stand_in_for_named_disclosures(self):
        src = m.read(m.REF)['sources']
        self.assertEqual([r['month'] for r in m.industry(src)], list(m.MONTHS))
        src['yc0406.html']['category'] = 'industry'
        with self.assertRaisesRegex(ValueError, 'industry release'):
            m.timeline(src)
        src['SMM2404.html']['sha256'] = src['SMM2403.html']['sha256']
        with self.assertRaisesRegex(ValueError, 'vintage'):
            m.industry(src)

    def test_raw_material_balance_and_delivery_denominator(self):
        table = ('2023年1-4月期初库存（1）3.00产量（2）13.00上交及销量合计（3）8.00'
                 '上交量（代加工）6.00上交量（代加工）占比75.00%销量（自产自销）2.00'
                 '期末库存（4）=（1）+（2）-（3）8.00')
        note = '截至6月30日锂云母库存量为2.00吨，较4月末下降75.00%'
        result = m.stock(table, note)
        self.assertEqual(result['return_share_of_deliveries_pct'], 75)
        self.assertEqual(result['may_jun_change_t'], -6)
        self.assertEqual(result['may_jun_change_pct'], -75)
        for bad in [table.replace('13.00', '12.00'), table.replace('75.00', '46.15'),
                    table.replace('6.00', '5.50'), table.replace('1-4', '1-3')]:
            with self.assertRaises(ValueError):
                m.stock(bad, note)
        with self.assertRaises(ValueError):
            m.stock(table, note.replace('75.00', '25.00'))

    def test_named_supplier_only_and_no_cross_period_leakage(self):
        text = ('2023年12月预付账款前五名江西兴锂科技有限公司20.00锂云母货款合计300.00'
                '2024年03月预付账款前五名江西兴锂科技有限公司1,020.00锂云母货款合计1,100.00')
        self.assertEqual(m.advances(text)['change'], 1000)
        with self.assertRaises(ValueError):
            m.advances(text.replace('江西兴锂', '其他公司', 1))

    def test_cross_year_stock_and_prior_columns(self):
        table = {}
        for year, key, page, segment in m.ANNUAL:
            table[key, page] = ('特钢业务\n销售量 吨 600 500 20%\n'+segment+
                                '\n销售量 吨 20 20 0%\n生产量 吨 20 20 0%\n库存量 吨 2 2 0%')
        self.assertEqual([row['ending_t'] for row in m.annual(table)], [2., 2., 2.])
        for field in ['生产量 吨 20 21', '生产量 吨 21 20']:
            wrong = table.copy()
            wrong[key, page] = wrong[key, page].replace('生产量 吨 20 20', field)
            with self.assertRaises(ValueError):
                m.annual(wrong)

    def test_portable_audit_and_quantity_drift(self):
        audit = m.validate(m.read(m.OUT))
        self.assertEqual(audit['evidence']['sources'], 27)
        self.assertEqual(audit['amounts']['linghui_2023']['may_jun_change_t'], -3919.17)
        self.assertEqual(audit['amounts']['keliyuan']['change'], 10000)
        audit['amounts']['yongxing_annual'][1]['ending_t'] = 0
        with self.assertRaisesRegex(ValueError, 'Published amounts'):
            m.validate(audit)


if __name__ == '__main__':
    unittest.main()
