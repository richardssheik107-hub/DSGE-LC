"""Portable #804 tests of dated settlement mapping and paired loss bounds."""
from math import log
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_pool_terminal as terminal


def crosswalk(month,source):
    previous = terminal.bridge.source.shift(month,-1)
    t = terminal.bridge.curve
    linked = str(previous in terminal.bridge.forecast.DAYS)
    row = dict(issue_month=previous,issue_day=previous+'-15',
               terminal_month=month,expiry_session_10=month+'-15',
               same_contract=t.name(previous,1),next_month_quoted_contract=t.name(month,1),
               terminal_scored_607='True',issue_scored_607=linked,linked_scored_607=linked,
               terminal_source=source,number_missing_sessions='0',all_ten_volumes_verified='True',
               signed_official_delivery='',next_spot_same_source='100',
               delivery_vwap_116='',expiry_spot_116='',expiry_raw_settle='111',
               next_month_basis_close_other_contract='155',
               conditional_vwap_low='95',conditional_vwap_high='109')
    if source=='116_reconstructed':
        row.update(delivery_vwap_116='101',expiry_spot_116='100')
    if source=='incomplete_daily_range':
        row.update(number_missing_sessions='1',all_ten_volumes_verified='False',
                   conditional_vwap_low='',conditional_vwap_high='')
    return row


class PoolTerminalTest(TestCase):
    def test_exact_proxy_uses_same_contract_and_expiry_spot(self):
        month = terminal.DAYS[0]  # preceded by original scoring gap
        r = crosswalk(month,'116_reconstructed')
        e = terminal.endpoint(r,month)
        self.assertEqual((r['issue_scored_607'],e['issue_day'][:7]),('False','2025-04'))
        self.assertEqual(e['contract'],'LC2505')
        self.assertFalse(e['official'])
        self.assertAlmostEqual(e['delta'],log(101./100.))
        self.assertEqual(e['interval'],(e['delta'],e['delta']))
        self.assertLess(e['trade_interval'][0],e['delta'])
        for key,bad in (('same_contract',r['next_month_quoted_contract']),
                        ('issue_month',month),('expiry_spot_116','99'),
                        ('signed_official_delivery','105')):
            with self.subTest(key=key), self.assertRaises(ValueError):
                terminal.endpoint(dict(r,**{key:bad}),month)

    def test_incomplete_range_never_uses_available_day_settlement(self):
        month = terminal.DAYS[2]
        r = crosswalk(month,'incomplete_daily_range')
        e = terminal.endpoint(r,month)
        self.assertIsNone(e['delta'])
        self.assertIsNone(e['interval'])
        self.assertEqual(e['status'],'missing')
        a = terminal.compare(e,.015,.005)
        self.assertIsNone(a['delivery'])
        self.assertIsNone(a['bounds'])
        self.assertAlmostEqual(a['signed_change'],-.010)

    def test_exact_signed_change_and_square_loss_identity(self):
        month = terminal.DAYS[1]
        e = terminal.endpoint(crosswalk(month,'116_reconstructed'),month)
        q = terminal.compare(e,-.012,.008)
        shift = e['delta']
        self.assertAlmostEqual(q['delivery']['pool']-q['delivery']['D'],q['signed_change'])
        self.assertAlmostEqual(q['delivery']['square_change']-q['spot']['square_change'],
                               2.*shift*q['signed_change'])
        self.assertEqual(q['bounds']['abs_change'],[q['delivery']['abs_change']]*2)

    def test_range_only_uses_endpoints_and_keeps_no_exact_comparison(self):
        month = terminal.DAYS[-1]
        e = terminal.endpoint(crosswalk(month,'daily_range_only'),month)
        a,b = -.02,.05
        q = terminal.compare(e,a,b)
        self.assertIsNone(q['delivery'])
        lo,hi = e['interval']
        x = np.linspace(lo,hi,1001)
        for key,y in (('abs_change',abs(b+x)-abs(a+x)),
                      ('square_change',(b+x)**2-(a+x)**2)):
            np.testing.assert_allclose(q['bounds'][key],[y.min(),y.max()],rtol=0.,atol=1.e-14)

    def test_signed_load_shape_and_aggregate_keeps_samples_separate(self):
        pattern = ('116_reconstructed','116_reconstructed','incomplete_daily_range',
                   'incomplete_daily_range','daily_range_only')
        signed = [crosswalk(d,s) for d,s in zip(terminal.DAYS,pattern,strict=True)]
        signed += [dict(terminal_month=str(i)) for i in range(19)]
        Public = {'private_output_sha256':{'crosswalk.csv':'a'*64}}
        original = terminal.read
        with (patch.object(terminal,'read') as reader,
              patch.object(terminal.bridge,'verify') as verify,
              patch.object(terminal,'rows',return_value=signed) as rows):
            # The registries are still checked from disk and the bridge receipt
            # is mocked. No private values are needed for the loader contract.
            reader.side_effect = lambda path: Public if path==terminal.bridge.PUBLIC else original(path)
            end,sha = terminal.load(Path.home(),'A')
            verify.assert_called_once_with(Public)
            self.assertEqual(rows.call_args.args[0].parts[-3:],('repository_recheck','A','crosswalk.csv'))
            self.assertEqual(rows.call_args.args[1],sha)
        a = dict.fromkeys(terminal.DAYS,-.013)
        b = dict.fromkeys(terminal.DAYS,.004)
        merged = terminal.summary(end,a,b)
        self.assertEqual(merged['coverage'],dict(spot=5,reconstructed=2,range_only=1,missing=2,official=0))
        self.assertEqual(merged['spot_same_reconstructed']['count'],2)
        self.assertEqual(merged['reconstructed']['count'],2)
        self.assertEqual(len(terminal.signature()),64)


if __name__=='__main__':
    main()

