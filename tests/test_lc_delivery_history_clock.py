import copy
import json
from math import log
import unittest

import numpy as np

from scripts.lc_evidence import delivery_history_clock as check, live_prequote as quote


def receipt(n=22):
    market = check.market
    dates = market.seq.DAYS[:n]
    models = {}
    for family, means in (('489', [1., 1., 1., 1.]), ('495', [3., 2., 1., 1.]),
                          ('532', [2., 2., 0., 0.])):
        models[family] = {
            'monthly': {'common': {'n': n, 'dates': list(dates)}},
            'series': {d: {'mean': list(means), 'month': market.opening(d)[0]} for d in dates},
        }
    panel = {d: dict(spot=1., primary=1., steel=3., stock=1., basis=1., g=2.,
                     prev=1.1, signal=.9) for d in dates}
    return {
        'id': 538, 'ix': 1, 'mode': 'free', 'denom': 'ratio',
        'scored': {'id': 535, 'policy': 'i1_free', 'denominator': 'ratio', 'models': models,
                   'values': list(market.FIELDS), 'market': panel},
    }


class HistoryClockTest(unittest.TestCase):
    def test_price_anchor_is_fixed_expiry_over_prior_rank_spot(self):
        dates = ['2099-01-18', '2099-02-05', '2099-02-06', '2099-02-17']
        b = quote.prior_day(dates, '2099-02-06T17:30', dates[0], dates[-1])
        first = {'code': 'LC9902', 'day': dates[0], 'price': 130, 'active': True,
                 'in_range': True, 'missing': False, 'thin': False}
        last = dict(first, day=b, price=135)
        signal, valid, _ = quote.update(first, last)
        self.assertTrue(valid)
        self.assertEqual(b, '2099-02-05')
        prev = log(130 / 125)
        panel = {'2099-02': {'prev': prev, 'signal': signal, 'g': .4}}
        direct = check.market.direct(panel, ['2099-02'])
        self.assertAlmostEqual(direct[0, 0], log(135 / 125))
        np.testing.assert_array_equal(direct[0, 1:], [.4, 0., 0.])
        with self.assertRaisesRegex(ValueError, 'Fixed expiry'):
            quote.update(first, dict(last, code='LC9903'))

    def test_partial_cohort_is_explicit_and_never_scores_rows(self):
        a = receipt(21)
        del a['scored']['market']
        for model in a['scored']['models'].values():
            del model['series']
        self.assertEqual(check.summary(a), dict(id=541, required_months=22, common_months=21,
                                                incomplete_common_window=1, comparisons=None))

    def test_shared_opening_skipped_target_and_intervening_source(self):
        scored = receipt()['scored']
        dates = check.market.seq.DAYS
        masks = check.shared_masks(scored['models'], dates)
        feb, march, may = [dates.index(m) for m in ('2026-02', '2026-03', '2025-05')]
        sources, _ = check.deletion.masks(dates, 'opening')
        december = masks['opening'][sources.index('2025-12')]
        self.assertFalse(december[feb])
        self.assertFalse(december[march])
        self.assertFalse(masks['opening'][sources.index('2025-04'), may])
        self.assertTrue(masks['opening'][sources.index('2026-01'), march])
        span, _ = check.deletion.masks(dates, 'span')
        self.assertFalse(masks['span'][span.index('2026-01'), march])
        scored['models']['532']['series']['2026-03']['month'] = '2026-01'
        with self.assertRaisesRegex(ValueError, 'same measured opening'):
            check.shared_masks(scored['models'], dates)

    def test_three_families_two_output_scopes_and_no_dated_payload(self):
        a = receipt()
        original = copy.deepcopy(a)
        result = check.summary(a)
        self.assertEqual(a, original)
        self.assertEqual(result['common_months'], 22)
        self.assertEqual(set(result['comparisons']), {'489', '495', '532'})
        comparisons = result['comparisons']
        for rule in check.RULES:
            primary, steel = [comparisons['489'][scope][rule] for scope in ('primary', 'steel')]
            total = primary['source_omissions']
            self.assertEqual(primary['output']['model_better'], total)
            self.assertEqual(steel['output']['direct_better'], total)
            self.assertEqual(comparisons['532']['primary'][rule]['joint']['tied'], total)
        public = json.dumps(result)
        for month in check.market.seq.DAYS:
            self.assertNotIn(month, public)
        self.assertNotIn('"series"', public)

    def test_joint_win_counts_match_source_deletion_reference(self):
        a = receipt()['scored']
        dates = check.market.seq.DAYS
        panel = a['market']
        y = check.market.observed(panel, dates, 'primary')
        base = check.market.direct(panel, dates)
        fit = np.asarray([a['models']['489']['series'][d]['mean'] for d in dates])
        summary = check.summary(receipt())['comparisons']['489']['primary']
        for rule in check.RULES:
            original, _ = check.deletion.deletion(y, base, fit, dates, rule)
            current = summary[rule]
            self.assertEqual(current['joint']['model_better'], original['wins'])
            self.assertEqual(current['source_omissions'], original['total'])
            self.assertEqual(current['minimum_retained'], original['min_retained'])

    def test_undefined_outputs_and_insufficient_retained_counts(self):
        y = np.ones((5, 4))
        y[:3, 3] = 0.
        base = y + 1.
        fit = y.copy()
        keep = np.asarray([[True, True, True, False, False], [False, False, False, True, True]])
        result = check.score(y, base, fit, keep)
        self.assertEqual(result['price'], dict(model_better=1, direct_better=0, tied=0, uninformative=1))
        self.assertEqual(result['joint'], dict(model_better=0, direct_better=0, tied=0, uninformative=2))

    def test_no_replacement_or_denominator_relabeling(self):
        a = receipt()
        a['scored']['models']['495']['monthly']['common']['dates'].reverse()
        with self.assertRaisesRegex(ValueError, 'whole-window common'):
            check.summary(a)
        a = receipt()
        a['scored']['denominator'] = 'level'
        with self.assertRaisesRegex(ValueError, 'matched #538'):
            check.summary(a)


if __name__ == '__main__':
    unittest.main()
