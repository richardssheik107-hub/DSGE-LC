"""Synthetic #748 checks plus its portable certified aggregate."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_delivery_gap as gap


class DispatchDeliveryGapTests(unittest.TestCase):
    def test_keeps_log_expectation_distinct_from_log_arithmetic_average(self):
        x = np.zeros((2, gap.NEXT+len(gap.trace.MEASURES)))
        current, future = 100., np.array([80., 128.])
        x[:, gap.START+gap.LOG_SPOT] = np.log(current)
        x[:, gap.NEXT+gap.LOG_SPOT] = np.log(future).mean()
        x[:, gap.START+gap.LOG_BASIS] = x[:, 3] = np.log(105./current)
        got = gap.model_month(x, 2)
        self.assertAlmostEqual(got['expected_log_growth'], np.log(future/current).mean())
        self.assertGreater(np.log(future.mean()/current), got['expected_log_growth']+.02)
        self.assertAlmostEqual(got['basis'], got['expected_log_growth']-got['expected_log_spot_over_forward'])
        x[0, 3] += .001
        with self.assertRaises(AssertionError):
            gap.model_month(x,2)

    def test_changing_terminal_holds_forecast_and_calendar_deflator_fixed(self):
        t, d = '2024-08','2024-09'
        p, f, pe, delivery = 100.,105.,112.,104.
        prior_basis = np.log(f/p)
        p_real = np.log(pe/p)-np.log(1.02)
        truth = {t:(0.,0.,0.,prior_basis), d:(p_real,0.,0.,0.)}
        forecast = {t:dict(expected_log_growth=.1,basis=.02,expected_log_spot_over_forward=.08)}
        data = dict(issue_month=t,terminal_month=d,same_contract='LC2409',issue_spot=p,F_close=f,
                    next_spot_same_source=pe,delivery_vwap_116=delivery,issue_basis=prior_basis)
        out = gap.comparison(data,truth,forecast)
        self.assertAlmostEqual(out['spot_real'], np.log(pe/p/1.02))
        self.assertAlmostEqual(out['delivery_real'], np.log(delivery/p/1.02))
        self.assertAlmostEqual(out['error_spot'], out['spot_real']-.1)
        self.assertAlmostEqual(out['error_delivery'], out['delivery_real']-.1)
        self.assertAlmostEqual(out['delivery_over_quote']-out['spot_over_quote'],
                               out['error_delivery']-out['error_spot'])
        self.assertNotEqual(out['market_basis'], out['basis'])

    def test_paired_loss_decomposition_keeps_cross_term(self):
        predictions = np.array([.04, .03, .02])
        errors = np.array([.03,-.03,.01])
        shifts = np.array([-.02,-.01,0.])
        panel = [dict(expected_log_growth=g, basis=.02, expected_log_spot_over_forward=g-.02,
                      market_basis=.018, spot_real=g+e, delivery_real=g+e+s, delivery_over_spot=s,
                      spot_over_quote=.05, delivery_over_quote=.05+s, error_spot=e,error_delivery=e+s)
                 for g,e,s in zip(predictions,errors,shifts,strict=True)]
        result = gap.sensitivity(panel)['loss_change']
        new = errors+shifts
        self.assertAlmostEqual(result['mse'], np.mean(new**2)-np.mean(errors**2))
        self.assertAlmostEqual(result['mse'], result['shift_mse']+result['cross'])
        self.assertEqual((result['wins'],result['losses'],result['ties']), (1,1,1))
        delta = abs(new)-abs(errors)
        expected = [(delta.sum()-v)/2 for v in delta]
        np.testing.assert_allclose(result['leave_one_mae'], [min(expected),max(expected)])
        panel[0]['error_delivery'] += .01
        with self.assertRaises(AssertionError):
            gap.sensitivity(panel)

    def test_same_contract_and_original_gap_are_mandatory(self):
        data = []
        delivery_months = gap.plan()['sample']['delivery_months']
        for t in gap.terminal.record.months('2024-07','2026-06'):
            u = gap.terminal.source.shift(t,1)
            data.append(dict(issue_month=t,terminal_month=u,same_contract=gap.terminal.curve.name(t,1),
                             next_month_quoted_contract=gap.terminal.curve.name(u,1),
                             issue_day=t+'-10', expiry_session_10=u+'-10',
                             linked_scored_607=str(t in gap.DAYS and u in gap.DAYS),
                             delivery_vwap_116='1' if u in delivery_months else '',
                             terminal_source='116_reconstructed', signed_official_delivery=''))
        with patch.object(gap,'rows',return_value=data):
            self.assertEqual([r['terminal_month'] for r in gap.market_rows(None,'sha')],delivery_months)
            early = next(r for r in data if r['issue_month']=='2025-03')
            early['linked_scored_607'] = 'True'
            with self.assertRaisesRegex(ValueError,'scoring gap'):
                gap.market_rows(None,'sha')
            early['linked_scored_607'] = 'False'
            early['same_contract'] = early['next_month_quoted_contract']
            with self.assertRaisesRegex(ValueError,'same expiring contract'):
                gap.market_rows(None,'sha')

    def test_registered_public_result_and_wrong_target_rejected(self):
        body = gap.read(gap.PUBLIC)
        sources = gap.prior()
        gap.verify(body,sources)
        self.assertEqual(body['overlap']['n'], 11)
        self.assertGreater(body['all22']['jensen_gap'], 0.)
        changed = deepcopy(body)
        changed['overlap']['loss_change']['cross'] += .01
        with self.assertRaisesRegex(ValueError,'cross term'):
            gap.verify(changed,sources)
        changed = deepcopy(body)
        changed['overlap']['means']['delivery_over_quote'] += .01
        with self.assertRaisesRegex(ValueError,'target change'):
            gap.verify(changed,sources)


if __name__ == '__main__':
    unittest.main()
