import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_news_announced as audit
from tests.test_lc_delivery_informed_sensitivity import releases, score_record


def case():
    original = score_record()
    panel = original['market']
    dates = list(audit.DAYS)
    arms = {}
    for name in audit.report.price.ARMS:
        series = {}
        for d in dates:
            x = panel[d]
            p = x['spot']
            prediction = {
                '544': [p, -p, -p, p], 'plan_only': [p, p / 2, -p, p], '550': [p, p, -p, p],
                'direct': [x['prev'] + x['signal'], x['g'], 0., 0.],
            }
            series[d] = dict(month=audit.MARKET.opening(d)[0], mean=prediction[name])
        arms[name] = dict(series=series, monthly=dict(dates=dates.copy(), n=len(dates)))
    return dict(id=552, family=550, policy='i1_free', market=panel, arms=arms, baseline=['hash_a', 'hash_b'],
                coverage=dict(targets=len(dates), dates=dates, missing={}))


class AnnouncedNewsTest(unittest.TestCase):
    def setUp(self):
        self.score = case()
        self.links = audit.prior.issue_links(*releases())
        self.flags = {d: i < 6 for i, d in enumerate(audit.DAYS)}

    def result(self):
        return audit.report_case(self.score, self.links, self.flags)

    def test_exact_five_arms_four_axes_and_count_compatible_schema(self):
        result = self.result()
        audit.validate_counts(result)
        scope = result['scopes']['primary']
        full = scope['all_targets']
        small = scope['before_quote']
        self.assertEqual(set(full['hits']), set(audit.ARMS))
        self.assertEqual(full['n'], 22)
        self.assertEqual(small['n'], 6)
        self.assertEqual(full['covariance']['550'], 'positive')
        self.assertEqual(full['covariance']['544'], 'negative')
        self.assertEqual(full['gains']['550_vs_544']['joint'], 'positive')
        self.assertEqual(set(full['gains']['550_vs_previous']), set(audit.MARKET.FIELDS) | {'joint'})
        self.assertEqual(small['hits']['550']['all'], 6)
        self.assertNotIn('perturbations', small)
        self.assertNotIn('558', json.dumps(result))

    def test_previous_benchmark_is_prior_basis_and_same_plan(self):
        values = audit.forecasts(self.score, list(audit.DAYS), self.links)
        row = self.score['market'][audit.DAYS[0]]
        np.testing.assert_array_equal(values['previous'][0], [row['prev'], row['g'], 0., 0.])
        np.testing.assert_array_equal(values['direct'][0], [row['prev'] + row['signal'], row['g'], 0., 0.])

    def test_six_perturbations_produce_only_aggregate_counts(self):
        table = self.result()['scopes']['primary']['perturbations']
        self.assertEqual(set(table), set(audit.prior.GROUPS))
        self.assertEqual(table['announcement']['panels'], 21)
        self.assertEqual(table['year']['suppressed_panels'], 1)
        self.assertEqual(table['equal_halves']['panels'], 2)
        value = json.dumps(table)
        self.assertTrue(all(d not in value for d in audit.DAYS))
        self.assertEqual(table['target']['covariance']['550']['same_as_full'], 22)

    def test_suppress_small_or_incomplete_comparison(self):
        self.flags[audit.DAYS[0]] = False
        self.assertIsNone(self.result()['scopes']['steel']['before_quote'])
        missing = self.score['coverage']['dates'].pop()
        self.score['coverage']['missing'][missing] = {'reason': 'synthetic'}
        for arm in self.score['arms'].values():
            arm['monthly']['dates'].remove(missing)
            arm['monthly']['n'] -= 1
            del arm['series'][missing]
        result = self.result()
        self.assertIsNone(result['scopes'])
        self.assertEqual(result['incomplete_common_window'], 1)

    def test_rejects_different_plan_only_axes_or_non_boolean_flag(self):
        self.score['arms']['plan_only']['series'][audit.DAYS[0]]['mean'][2] += .1
        with self.assertRaisesRegex(AssertionError, 'hold the other axes'):
            self.result()
        self.flags[audit.DAYS[0]] = 1
        with self.assertRaisesRegex(ValueError, 'timing flag'):
            self.result()

    def test_invalid_denominator_is_uninformative_not_tied(self):
        for row in self.score['market'].values():
            row['basis'] = 0.
        table = self.result()['scopes']['primary']
        self.assertIsNone(table['all_targets']['gains']['550_vs_544'])
        z = table['perturbations']['target']['joint_gain']['550_vs_544']
        self.assertEqual(z['uninformative'], 22)
        self.assertEqual(z['zero'], 0)

    def test_replay_verifies_a_b_and_never_parses_the_old_solver_records(self):
        base = (Path.cwd().parent / 'synthetic-news-announced-570').resolve()
        a = dict(scored=self.score)
        b = copy.deepcopy(a)

        def digest(path):
            if '排产比较547' in path.parts:
                return 'hash_a' if path.parent.name == 'A' else 'hash_b'
            self.assertIn('公告复查556', path.parts)
            return 'receipt_a' if path.parent.name == 'A' else 'receipt_b'

        with patch.object(audit, 'read', side_effect=[a, b]) as reads, \
                patch.object(audit, 'check_hashes') as check, \
                patch.object(audit, 'digest', side_effect=digest):
            self.assertEqual(audit.read_score(base, 'i1_free'), self.score)
            self.assertEqual(check.call_count, 4)
            self.assertTrue(all('公告复查556' in args[0][0].parts for args in reads.call_args_list))
        b['scored']['market'][audit.DAYS[0]]['prev'] += .01
        with patch.object(audit, 'read', side_effect=[a, b]), \
                patch.object(audit, 'check_hashes'), patch.object(audit, 'digest', side_effect=digest):
            with self.assertRaisesRegex(ValueError, 'Identical and stable'):
                audit.read_score(base, 'i1_free')


if __name__ == '__main__':
    unittest.main()
