"""Factual-unit, temporal and display checks for synthetic use records."""

from decimal import Decimal
import unittest

from scripts.lc_evidence import dispatch_use_bridge as bridge


def fixture(value='20.50', posted='2026-06-04 10:00', days='260604', dates=''):
    month = '2026-05'
    url = f'https://xny.mysteel.com/a/{days}10/CAFE0123.html'
    grades = bridge._clock(month, posted, url, dates)
    row = dict(date=month, metric=bridge.MONTHLY, unit='吨', source='Mysteel', url=url,
               value=value, published=posted, quality=grades['quality'], origin='new', evidence=bridge.BODY,
               url_day=grades['url_day'], structured_dates=dates, sha256='0'*64)
    body = dict(row, quality='public_body', note='', page_time=posted, selector='#article-content p',
                page_month=month, index_sha256='1'*64, summary_value=value)
    return row, body


class MonthlyUseTests(unittest.TestCase):
    def test_strict_after_month_and_use_units(self):
        row, body = fixture()
        got = bridge._entry(row, body, body, None, None)
        self.assertTrue(got['strict'])
        self.assertEqual((got['value'], got['half'], got['url']), (20.5, .005, row['url']))
        for invalid in ('万吨', '吨LCE'):
            with self.assertRaisesRegex(ValueError, 'physical tonnes'):
                bridge._entry(dict(row, unit=invalid), body, None, None, None)

    def test_date_disagreement_later_metadata_and_in_month_are_separate(self):
        row, body = fixture(posted='2026-05-30 10:00', days='260601', dates=(
            '2026-05-30T10:00:00+08:00|2026-06-03T12:00:00+08:00'))
        got = bridge._entry(row, body, None, None, None)
        self.assertEqual(got['quality'], 'pre_month_end')
        self.assertTrue(got['date_conflict'] and got['in_period'] and got['possible_revision'])
        self.assertEqual(got['later_structured_day'], '2026-06-03')
        with self.assertRaisesRegex(ValueError, 'evidence grade'):
            bridge._entry(dict(row, quality='strict'), body, None, None, None)

    def test_same_day_release_can_still_have_later_structured_metadata(self):
        row, body = fixture(dates='2026-06-04T10:00:00+08:00|2026-06-05T14:00:00+08:00')
        got = bridge._entry(row, body, None, None, None)
        self.assertTrue(got['strict'] and got['possible_revision'])
        self.assertFalse(got['date_conflict'])

    def test_conflicting_legacy_or_lookup_amount_fails_closed(self):
        row, body = fixture()
        with self.assertRaisesRegex(ValueError, 'lookup conflicts'):
            bridge._entry(row, body, dict(body, value='20.49'), None, None)
        with self.assertRaisesRegex(ValueError, 'signed #498'):
            bridge._entry(dict(row, origin='existing'), body, None,
                          {'频率':'月','数量吨':'20.49','发布时点':row['published'],'来源':row['url']}, None)

    def test_summary_requires_old_body_and_only_establishes_its_display_precision(self):
        row, body = fixture(value='20')
        row.update(origin='existing', evidence=bridge.LOGIN)
        body.update(quality='summary_only', value='', selector='', page_month='')
        old = {'频率':'月', '数量吨':'20', '发布时点':row['published'], '来源':row['url'], '证据':'已核对登录正文'}
        login = {'数据表':'碳酸锂月耗用', '统计期':row['date'], '单位':'吨',
                 '来源':row['url'], '发布时点':row['published'], '数值':'20'}
        got = bridge._entry(row, body, None, old, login, (Decimal('20'), row['published']))
        self.assertEqual(got['half'], .5)
        self.assertEqual(got['half_source'], 'matching_legacy_and_current_summary_display')
        self.assertEqual(got['evidence'], 'signed_body_summary_crosscheck')
        self.assertIsNone(bridge._entry(row, body, None, old, login)['half'])
        with self.assertRaisesRegex(ValueError, 'display and current summary differ'):
            bridge._entry(row, body, None, old, login, (Decimal('20.0'), row['published']))
        with self.assertRaisesRegex(ValueError, 'cannot replace'):
            bridge._entry(row, body, None, dict(old, 证据='摘要'), login)


if __name__ == '__main__':
    unittest.main()
