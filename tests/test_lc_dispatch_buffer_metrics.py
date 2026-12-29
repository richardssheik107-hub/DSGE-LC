import json
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_buffer_metrics as metrics


def sample():
    days = metrics.forecast.DAYS
    actual = np.full((len(days), 4), .05)
    branches, plans, old = [None]*len(days), [None]*len(days), []
    for d, j in zip(metrics.DAYS, metrics.LAYERS, strict=True):
        i = days.index(d)
        a = np.zeros((8**(j+1), len(metrics.FIELDS)))
        a[:, :4] = actual[i]
        if d == metrics.FAILED[0]:
            a[:, 2] = -.02
        a[:, metrics.INDEX['execution']] = a[:, 1]
        old.append(a)
        branches[i], plans[i] = a[:, :4].copy(), np.zeros(len(a))
    data = dict(dates=days, actual=actual, branches=branches, branch_plan=plans,
                plan=np.zeros(len(days)), sha256={})
    return data, old, [z.copy() for z in old]


class BufferMetricTests(unittest.TestCase):
    def test_complete_whole_group_and_private_scores(self):
        data, old, new = sample()
        new[1][:, 2] = .04
        public, private = metrics._compare(data, old, new)
        self.assertTrue(public['gates']['score_go_forward'])
        self.assertEqual(public['hits']['new']['joint_sign'], 3)
        self.assertEqual(public['hits']['old']['joint_sign'], 2)
        self.assertAlmostEqual(private['equally_weighted_energy']['old'], .07/3)
        self.assertAlmostEqual(private['equally_weighted_energy']['new'], .01/3)
        self.assertAlmostEqual(private['months'][metrics.DAYS[1]]['new']['stock_error'], .01)
        self.assertEqual(len(private['months'][metrics.DAYS[-1]]['paired_means']), 8)
        self.assertNotIn(metrics.DAYS[1], json.dumps(public, allow_nan=False))
        json.dumps(private, allow_nan=False)

    def test_cannot_trade_one_jointly_correct_month_for_another(self):
        data, old, new = sample()
        new[0][:, 0] = -.001
        new[1][:, 2] = .05
        public, _ = metrics._compare(data, old, new)
        self.assertEqual(public['hits']['old']['joint_sign'], public['hits']['new']['joint_sign'])
        self.assertTrue(public['gates']['no_energy_deterioration'])
        self.assertFalse(public['gates']['no_joint_direction_lost'])
        self.assertFalse(public['gates']['score_go_forward'])

    def test_tie_on_failed_start_is_not_improvement(self):
        data, old, new = sample()
        new[1][:, 2] += .25*metrics.TOL
        public, _ = metrics._compare(data, old, new)
        self.assertFalse(public['gates']['failed_start_improved'])
        self.assertTrue(public['gates']['no_energy_deterioration'])

    def test_mean_energy_deterioration_blocks_even_if_may_improves(self):
        data, old, new = sample()
        new[1][:, 2] = .04
        new[2][:, 0] = .5
        public, _ = metrics._compare(data, old, new)
        self.assertTrue(public['gates']['failed_start_improved'])
        self.assertTrue(public['gates']['no_joint_direction_lost'])
        self.assertFalse(public['gates']['no_energy_deterioration'])

    def test_partial_dates_or_changed_frozen_addresses_are_rejected(self):
        data, old, new = sample()
        with self.assertRaisesRegex(ValueError, 'opening pairs'):
            metrics._compare(data, old, [new[0][:-8], *new[1:]])
        old[2][0, 0] += .001
        with self.assertRaisesRegex(ValueError, 'signed #733 address'):
            metrics._compare(data, old, new)

    def test_registration(self):
        metrics._register()
