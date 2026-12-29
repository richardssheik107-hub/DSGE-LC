"""Portable #739 checks for contract mapping, range coverage and publication shape."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from scripts.lc_evidence import dispatch_delivery_terminal as terminal


def quote(day, close, lots=2, settle=None):
    return dict(d=day, o=close, h=close+5, l=close-5, c=close,
                s=close if settle is None else settle, v=lots, p=1)


def dates(month):
    return [f'{month}-{i:02}' for i in range(1, 14)]


class DispatchDeliveryTerminalTests(unittest.TestCase):
    def setUp(self):
        self.code = 'LC2604'
        self.calendar = dates('2026-04')

    def test_missing_raw_bar_does_not_make_a_full_window_bound(self):
        bars = {day: quote(day, 100+i) for i, day in enumerate(self.calendar[:9])}
        rows, end = terminal.sessions(self.code, self.calendar, {self.code:bars}, {}, None)
        self.assertEqual(end['terminal_source'], 'incomplete_daily_range')
        self.assertEqual(end['number_missing_sessions'], 1)
        self.assertIsNone(end['conditional_vwap_low'])
        self.assertIsNone(end['expiry_raw_settle'])
        self.assertIsNone(rows[-1]['lots'])
        self.assertEqual(rows[-1]['daily_status'], 'archive_gap')

    def test_ten_complete_daily_bars_give_conditional_bounds_without_vwap(self):
        bars = {day: quote(day, 100+10*i, lots=i+1) for i,day in enumerate(self.calendar[:10])}
        bars[self.calendar[9]]['s'] = 160
        rows, end = terminal.sessions(self.code, self.calendar, {self.code:bars}, {}, None)
        self.assertEqual(end['terminal_source'], 'daily_range_only')
        self.assertEqual(end['expiry_raw_settle'], 160)
        self.assertEqual(end['expiry_close'], 190)
        self.assertIsNone(end['delivery_vwap_116'])
        self.assertIsNone(end['signed_official_delivery'])
        self.assertEqual(end['conditional_vwap_low'], 155)
        self.assertEqual(end['conditional_vwap_high'], 165)
        self.assertEqual(sum(r['is_E'] for r in rows), 1)

    def test_verified_zero_expiry_still_permits_reconstruction(self):
        bars = {day: quote(day, 100, settle=102) for day in self.calendar[:9]}
        old = {day: dict(volume=2., turnover=204., close=100., raw=102.) for day in self.calendar[:9]}
        old[self.calendar[9]] = dict(volume=0., turnover=0., close=None, raw=None)
        rows, end = terminal.sessions(self.code,self.calendar,{self.code:bars},old,dict(volume=18.,vwap=102.))
        self.assertEqual(end['terminal_source'], '116_reconstructed')
        self.assertEqual(end['delivery_vwap_116'], 102)
        self.assertIsNone(end['expiry_raw_settle'])
        self.assertEqual(end['expiry_lots'], 0)
        self.assertEqual(rows[-1]['daily_status'], 'verified_zero')
        with self.assertRaisesRegex(ValueError, 'signed values disagree'):
            terminal.sessions(self.code,self.calendar,{self.code:bars},old,dict(volume=18.,vwap=100.))

    def test_same_contract_through_expiry_and_natural_month_gap(self):
        calendar = {m:dates(m) for m in terminal.record.months('2025-02','2025-06')}
        spot = {}
        raw = {}
        for i, m in enumerate(calendar):
            p = 100+i
            f = 125+i
            code = terminal.curve.name(m, 1)
            d = calendar[m][9]
            spot[m] = dict(day=d, contract=code, close=f, settle=f, spot=p, source_p='book',
                           cpi=1., dp=terminal.log(p/(p-1)))
            maturity = terminal.source.shift(m, 1)
            if maturity in calendar:
                raw[code] = {day:quote(day, f+5) for day in calendar[maturity][:10]}
                raw[code][d] = quote(d, f)
        with patch.object(terminal.forecast, 'DAYS', ('2025-03','2025-05')):
            panel, sessions = terminal.crosswalk(spot, calendar, raw, {}, {})
        by_issue = {row['issue_month']:row for row in panel}
        self.assertEqual(len(sessions), 40)
        self.assertFalse(any(row['linked_scored_607'] for row in panel))
        march = by_issue['2025-03']
        self.assertEqual((march['same_contract'], march['next_month_quoted_contract']), ('LC2504','LC2505'))
        self.assertEqual(march['expiry_close'], march['F_close']+5)
        self.assertEqual(march['next_spot_same_source'], spot['2025-04']['spot'])
        self.assertFalse(march['terminal_scored_607'])
        self.assertEqual(by_issue['2025-04']['terminal_month'], '2025-05')

    def test_public_report_has_only_aggregate_records_and_private_output_hashes(self):
        public = terminal.record.read(terminal.PUBLIC)
        terminal.verify(public)
        self.assertEqual(public['summary']['target_607']['same_source_spot'], 22)
        self.assertEqual(public['summary']['linked_607']['reconstructed'], 11)
        self.assertEqual(public['post_116_ranges']['ranges'], 6)
        for key, edit in (('post_116_ranges', dict(months=['2025-10'])),
                          ('summary', dict(crosswalk=dict(public['summary']['crosswalk'], official=1))),
                          ('private_output_sha256', dict(private_source='must remain local'))):
            changed = deepcopy(public)
            changed[key].update(edit)
            with self.assertRaises(ValueError):
                terminal.verify(changed)


if __name__ == '__main__':
    unittest.main()
