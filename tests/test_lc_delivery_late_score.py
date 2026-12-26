"""Synthetic calendar, execution and failure-denominator checks for #563."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_late_score as m
from tests.test_lc_delivery_informed_score import root
from tests.test_lc_delivery_update_score import PlanTree, original, resolved


def expected_root(t, cover, k, ratio):
    a = root(t, cover, k, 1.)
    a[17] = t.m.c0.q*ratio
    return a


class LateScoreTest(unittest.TestCase):
    def setUp(self):
        self.t = PlanTree()
        self.t.m.prob = np.full(16, 1/16)
        self.announcements = {d: dict(month=m.market.month_offset(d, -2), first=m.market.month_offset(d, -1),
                                     cover=.5, ratio=np.exp(.03+.001*i), revision=np.exp(.03+.002*i))
                              for i, d in enumerate(m.DATES)}
        self.actual = {d: [.04, -.02] for d in m.DATES}
        self.visits = []
        self.missing = set()
        self.wrong_update = False
        for p in (patch.object(m, 'fingerprints', return_value={}),
                  patch.object(m.opening, 'root', side_effect=expected_root)):
            p.start()
            self.addCleanup(p.stop)

    def loader(self, d, k):
        self.visits.append((d, k))
        if (d, k) in self.missing:
            return None
        item = self.announcements[d]
        x, v = original(self.t, item['cover'], k, np.log(item['ratio']))
        g = np.log(item['revision'])
        X, V = resolved(self.t, x, v, 1, g+.002 if self.wrong_update else g)
        return x, v, X, V

    def score(self):
        return m.score(self.t, self.loader, self.announcements, self.actual)

    def test_four_physical_arms_and_separate_execution_and_inventory(self):
        r = self.score()
        self.assertEqual(m.DATES, ('2026-07', '2026-08', '2026-09', '2026-10', '2026-11'))
        self.assertEqual(self.visits, [(d, k) for d in m.DATES for k in range(8)])
        self.assertEqual(r['coverage'], dict(expected=5, complete=5, status='complete', missing={}))
        first = r['dates'][m.DATES[0]]
        tests = {'announcement': [.03, 0.], 'old': [.02, -.02],
                 'plan_only': [.07, -.02], 'updated': [.04, .01]}
        for k, y in tests.items():
            np.testing.assert_allclose(first['forecasts'][k]['mean'], y, atol=1.e-12)
        self.assertAlmostEqual(first['observed_execution'], .01)
        self.assertAlmostEqual(first['accounting']['old_execution'], .04)
        self.assertAlmostEqual(first['accounting']['new_execution'], .01)
        self.assertAlmostEqual(first['accounting']['plan_information'], .05)
        self.assertAlmostEqual(first['accounting']['execution_change'], -.03)
        whole = r['aggregate']
        self.assertEqual(whole['arms']['updated']['stock_down'], 0)
        self.assertEqual(whole['arms']['old']['direction_hits']['joint'], 5)
        self.assertEqual(whole['arms']['updated']['direction_hits']['joint'], 0)
        self.assertAlmostEqual(whole['arms']['updated']['relative_rmse'][0], 0.)
        self.assertAlmostEqual(whole['arms']['updated']['relative_rmse'][1], 1.5)
        self.assertAlmostEqual(whole['execution']['models']['updated']['mae'], 0.)
        self.assertEqual(first['forecasts']['updated']['branches']['matched']['output'], 64)
        self.assertEqual(first['forecasts']['updated']['branches']['matched']['stock'], 0)
        self.assertEqual(json.loads(json.dumps(r, allow_nan=False)), r)

    def test_not_one_partial_month_is_dropped_or_scored_as_a_whole(self):
        failed = m.DATES[2]
        self.missing.update(((failed, 2), (failed, 7)))
        r = self.score()
        self.assertEqual(len(r['dates']), 5)
        self.assertEqual(len(self.visits), 40)
        self.assertEqual(r['coverage']['missing'], {failed: [2, 7]})
        self.assertEqual(r['coverage']['complete'], 4)
        self.assertIsNone(r['aggregate'])
        failed_record = r['dates'][failed]
        self.assertEqual(failed_record['accepted_pairs'], 6)
        self.assertEqual(failed_record['actual'], self.actual[failed])
        self.assertIsNotNone(failed_record['forecasts']['announcement'])
        self.assertTrue(all(failed_record['forecasts'][k] is None for k in m.ARMS[1:]))
        self.assertIsNone(failed_record['accounting'])
        self.assertIsNotNone(r['dates'][m.DATES[-1]]['forecasts']['updated'])

    def test_bad_target_clock_and_missing_actual_block_before_loading(self):
        d = m.DATES[0]
        wrong = deepcopy(self.announcements)
        wrong[d]['first'] = wrong[d]['month']
        with self.assertRaisesRegex(ValueError, 'natural-month clock'):
            m.score(self.t, self.loader, wrong, self.actual)
        unavailable = dict(self.actual)
        unavailable.pop(d)
        with self.assertRaisesRegex(ValueError, 'all five'):
            m.score(self.t, self.loader, self.announcements, unavailable)
        self.assertEqual(self.visits, [])

    def test_wrong_updated_announcement_rejected(self):
        self.wrong_update = True
        with self.assertRaises(AssertionError):
            self.score()

    def test_degenerate_stock_normalization_remains_private_and_nullable(self):
        self.actual = {d: [.04, 0.] for d in m.DATES}
        whole = self.score()['aggregate']
        self.assertIsNone(whole['arms']['old']['relative_rmse'][1])
        self.assertIsNone(whole['arms']['old']['joint_relative_rmse'])
        self.assertEqual(whole['contrasts']['old_to_updated']['status'], 'insufficient_months_or_variation')
        self.assertFalse(hasattr(m, 'summary'))
