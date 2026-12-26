import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_news_sensitivity as audit
from tests.test_lc_delivery_informed_sensitivity import releases, score_record


BASELINE = ['a' * 64, 'b' * 64]


def fixtures():
    original = score_record()
    original['policy'] = 'i1_free'
    panel = original['market']
    old = original['models']['544']['series']
    dates = list(audit.DAYS)

    def arm(label):
        rows = {}
        for d in dates:
            row = panel[d]
            p = row['spot']
            measures = {
                '550': [p, p, -p, p], '558': [p, -p, -p, p], 'plan_only': [p, 0., 0., 0.],
                'direct': [row['prev'] + row['signal'], row['g'], 0., 0.],
                'same_information': [row['prev'], row['g'], 0., 0.],
                'later_quote': [p, p, -p, p],
            }
            rows[d] = copy.deepcopy(old[d]) if label == '544' else {
                'mean': measures[label], 'month': old[d]['month']
            }
        return dict(series=rows, monthly={'n': len(dates), 'dates': dates.copy()})

    def receipt(names):
        return dict(baseline=BASELINE.copy(), policy=original['policy'], market=copy.deepcopy(panel),
                    coverage={'targets': len(dates), 'dates': dates.copy(), 'missing': {}},
                    arms={name: arm(name) for name in names})

    return original, receipt(audit.update.price.ARMS), receipt(audit.memory.score.ARMS)


class NewsSensitivityTest(unittest.TestCase):
    def setUp(self):
        self.original, self.announcement, self.history = fixtures()
        self.links = audit.prior.issue_links(*releases())

    def summarize(self):
        return audit.summary(self.original, self.announcement, self.history, self.links, BASELINE)

    def test_comparators_and_covariance_use_the_registered_information(self):
        result = self.summarize()
        self.assertEqual(result['common_months'], 22)
        primary = result['scopes']['primary']['full']
        self.assertEqual(primary['covariance']['550']['direction'], 'positive')
        self.assertEqual(primary['covariance']['558']['direction'], 'negative')
        self.assertEqual(primary['joint_gain']['550_vs_direct']['direction'], 'positive')
        self.assertEqual(set(primary['joint_gain']), set(audit.COMPARISONS))
        self.assertNotIn('later_quote', primary['covariance'])
        self.assertNotIn('plan_only', primary['covariance'])

    def test_keeps_real_source_omissions_and_fixed_splits_without_small_window_ranges(self):
        result = self.summarize()
        scope = result['scopes']['primary']
        sensitive = scope['sensitivity']
        totals = [(sensitive[k]['panels'], sensitive[k]['suppressed_panels'])
                  for k in ('target', 'opening', 'span', 'announcement', 'year', 'equal_halves')]
        self.assertEqual(totals, [(22, 0), (25, 0), (25, 0), (21, 0), (3, 1), (2, 0)])
        self.assertNotIn('interval', json.dumps(sensitive))
        self.assertIn('pooled_deletion_interval', scope['full']['joint_gain']['550_vs_544'])
        text = json.dumps(result)
        self.assertTrue(all(d not in text for d in audit.DAYS))
        self.assertNotIn('issue-', text)

    def test_incomplete_cohort_never_scores_a_partial_result(self):
        record = self.history
        missing = record['coverage']['dates'].pop()
        record['coverage']['missing'][missing] = {'reason': 'synthetic'}
        for arm in record['arms'].values():
            del arm['series'][missing]
            arm['monthly']['dates'].remove(missing)
            arm['monthly']['n'] -= 1
        result = self.summarize()
        self.assertEqual(result, dict(required_months=22, common_months=21,
                                      incomplete_common_window=1, scopes=None))

    def test_duplicate_target_and_changed_signoff_are_rejected(self):
        self.history['coverage']['dates'].append(audit.DAYS[-1])
        with self.assertRaisesRegex(ValueError, 'ordered unique targets'):
            self.summarize()
        self.history['coverage']['dates'].pop()
        self.history['baseline'][0] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'Same signed baseline bytes'):
            self.summarize()

    def test_embedded_544_and_same_information_vector_are_verified(self):
        day = audit.DAYS[0]
        self.announcement['arms']['544']['series'][day]['mean'][0] += .1
        with self.assertRaisesRegex(AssertionError, 'Embedded #544'):
            self.summarize()
        self.original, self.announcement, self.history = fixtures()
        self.history['arms']['same_information']['series'][day]['mean'][0] += .1
        with self.assertRaisesRegex(AssertionError, 'same-information'):
            self.summarize()

    def test_denominator_failures_and_conservative_grid_rounding(self):
        y = np.ones((22, 4))
        y[:, 3] = 0.
        forecasts = {name: y.copy() for name in ('544', '550', '558', 'direct_550', 'direct_558')}
        full = audit.scores(y, forecasts, np.ones(len(y), dtype=bool))
        self.assertTrue(all(v is None for v in full['joint_gain'].values()))
        self.assertEqual(audit.interval([-.011, .081, None], .05), {'lower_bin': -1, 'upper_bin': 2})
        self.assertIsNone(audit.interval([None], .05))

    def test_exact_two_private_copies_are_required(self):
        base = (Path.cwd().parent / 'synthetic-signoff-564').resolve()
        a = {'scored': {'id': 552, 'family': 550, 'policy': 'i1_free'}, 'audit': {'attempts': 176}}
        b = copy.deepcopy(a)
        b['audit']['attempts'] = 175
        with patch.object(audit, 'read', side_effect=[a, b]), \
                patch.object(audit, 'check_hashes') as checks, \
                patch.object(audit, 'digest', return_value='a' * 64):
            with self.assertRaisesRegex(ValueError, 'stable private A/B'):
                audit.read_pair(base, 'i1_free', '556')
            self.assertEqual(checks.call_count, 4)


if __name__ == '__main__':
    unittest.main()
