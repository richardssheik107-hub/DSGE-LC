from decimal import Decimal
import unittest

from scripts.lc_evidence import dispatch_spot_bridge as bridge


def row(date='2026-07-14', source=bridge.HICEND, value='100', **fields):
    return dict(dict(date=date, source=source, metric=bridge.METRIC, value=value, unit='CNY/t',
                     published='2026-07-15', url='https://example.com/a.pdf#page=4', sha256='a' * 64,
                     lc_contract='LC2609', lc_close='112', basis='-12', report_date_check='matched'),
                **fields)


class SpotBridgeTests(unittest.TestCase):
    def test_rank_uses_union_without_counting_duplicates(self):
        dates, contracts = bridge.calendar([
            {'contract': 'LC2608', 'close': {'2026-07-09': 100, '2026-07-10': 101}},
            {'contract': 'LC2609', 'close': {'2026-07-09': 99, '2026-07-13': 110}},
        ])
        self.assertEqual(bridge.rank(dates, '2026-07-13'), 3)
        self.assertEqual(contracts['LC2608']['close']['2026-07-09'], 100)

    def test_same_quote_level_is_not_original_series_lineage(self):
        d = '2026-07-14'
        direct = row(source='Public republication', published='')
        result = bridge.comparison(d, direct, row(), None)
        self.assertTrue(result['direct_vs_proxy'])
        self.assertIsNone(result['direct_vs_original'])
        self.assertFalse(result['original_series_eligible'])
        self.assertFalse(result['earliest_availability_proved'])
        self.assertIsNone(result['observations'][0]['report_date'])
        overlap = bridge.comparison(d, direct, row(value='101'), Decimal('100.0000000001'))
        self.assertTrue(overlap['direct_vs_original'])
        self.assertTrue(overlap['original_series_eligible'])
        self.assertFalse(overlap['proxy_vs_original'])

    def test_quote_validation_rejects_different_clock_contract_and_basis(self):
        d, following = '2026-07-14', '2026-07-15'
        bars = {'LC2609': {'close': {d: 112}}, 'LC2608': {'close': {d: 111}}}
        fact = [following, 'https://example.com/a.pdf', 'a' * 64, 4, True, 100,
                'LC2609', -12, 'LC2609', 112, 'ok']
        facts = {following: [fact]}
        self.assertEqual(bridge.verify_level(row(), d, following, bars, facts), 100)
        for changes in ({'lc_contract': 'LC2608'}, {'value': '101'}, {'published': d}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, 'next report date'):
                bridge.verify_level(row(**changes), d, following, bars, facts)
        with self.assertRaisesRegex(ValueError, 'PDF fact'):
            bridge.verify_level(row(sha256='b' * 64), d, following, bars, facts)
        with self.assertRaisesRegex(ValueError, 'PDF fact'):
            bridge.verify_level(row(lc_contract='LC2608', lc_close='111', basis='-11'),
                                d, following, bars, facts)

    def test_nearby_sessions_and_replacements_are_separate(self):
        dates = ['2026-07-10', '2026-07-13', '2026-07-14', '2026-07-15', '2026-07-16']
        d = dates[2]
        daily = {dates[1]: row(date=dates[1], value='95'),
                 dates[3]: row(date=dates[3], source='Fallback')}
        statuses = {dates[3]: {'status': 'unparsed'}}
        output = bridge.near(dates, d, daily, {}, statuses, {}, Decimal('100'))
        self.assertEqual([(r['offset'], r['day']) for r in output],
                         [(-2, dates[0]), (-1, dates[1]), (1, dates[3]), (2, dates[4])])
        self.assertEqual(output[0]['observations'], [])
        self.assertLess(output[1]['same_reporter_log_change_from_target'], 0)
        self.assertEqual(output[2]['reporter_status'], 'unparsed')
        self.assertNotIn('same_reporter_log_change_from_target', output[2])
        with self.assertRaisesRegex(ValueError, 'Same-day only'):
            bridge.comparison(d, daily[dates[1]], None, None)
