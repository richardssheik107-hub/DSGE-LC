import unittest
from copy import deepcopy
from math import exp, log
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_cover_release as release


def observation(day, truth, lags=(1., 0.6, 0.5, 0.4), use=-1):
    inventory = release.data.inventory
    output = {inventory.shift(day, -k): value for k, value in enumerate(lags, 1)
              if value is not None}
    output[day] = exp(truth[1])
    prior = inventory.shift(day)
    dlog_i, dlog_q = truth[2], truth[1]
    cover = dict(ratio=dlog_i - dlog_q,
                 daily=dlog_i - dlog_q + log(inventory.days(day) / inventory.days(prior)))
    for key, lag in (('trailing3', 0), ('prior3', 1)):
        before, after = (inventory.rolling(output, month, lag) for month in (prior, day))
        if before is None or after is None:
            cover[key] = None
        else:
            cover[key] = dlog_i - log((after[0] / after[1]) / (before[0] / before[1]))
    signs = {key: None if value is None else inventory.sign(value) for key, value in cover.items()}
    return dict(q_lags=lags, dlog_i=dlog_i, dlog_q=dlog_q, dlog_coverage=cover,
                signs=dict(tonnes=inventory.sign(dlog_i), use=use, **signs))


class CoverReleaseTests(unittest.TestCase):
    def test_rolling_changes_with_current_output_but_lagged_uses_old_clock(self):
        day = '2025-11'
        truth = np.array([0.2, log(1.2), 0.05, 0.3])
        observed = observation(day, truth)
        branches = np.tile(truth, (64, 1))
        branches[::2, 1] = log(0.25)
        scored = release.target(day, observed, branches, truth)
        self.assertEqual(scored['daily']['support']['cover'].sum(), 32)
        self.assertEqual(scored['rolling3']['support']['cover'].sum(), 32)
        self.assertEqual(scored['lagged3']['support']['cover'].sum(), 64)
        self.assertTrue(all(scored[k]['opposite'] for k in ('daily', 'rolling3', 'lagged3')))

    def test_missing_lag_cannot_be_filled_and_observed_stock_cannot_be_replaced(self):
        day = '2025-11'
        truth = np.array([0.2, log(1.2), 0.05, 0.3])
        observed = observation(day, truth, (1., 0.6, 0.5, None))
        branches = np.tile(truth, (64, 1))
        observed['estimated_title_stock_change'] = -0.25
        scored = release.target(day, observed, branches, truth)
        self.assertTrue(scored['rolling3']['build'])
        self.assertEqual(scored['rolling3']['support']['all_close'].sum(), 64)
        self.assertNotIn('lagged3', scored)
        observed['dlog_i'] = observed['estimated_title_stock_change']
        with self.assertRaises(AssertionError):
            release.target(day, observed, branches, truth)

    def test_november_case_requires_one_branch_under_all_three_clocks(self):
        days = ('2025-02', '2025-11')
        truth = np.tile([0.2, log(1.2), 0.05, 0.3], (2, 1))
        obs = {day: observation(day, row) for day, row in zip(days, truth, strict=True)}
        branches = [np.tile(truth[0], (64, 1)), np.tile([0.2, log(2.3), 0.4, 0.3], (64, 1))]
        branches[1][::2] = [0.2, log(0.7), 0.09, 0.3]
        dated = release.target(days[1], obs[days[1]], branches[1], truth[1])
        self.assertTrue(all(dated[k]['support']['build_down'].any()
                            for k in ('daily', 'rolling3', 'lagged3')))
        with patch.object(release, 'DAYS', days):
            split = release.summarise(obs, truth, branches)
            self.assertEqual(split['case'], dict(any=False, with_market=False,
                                                with_market_close=False, means=True))
            self.assertEqual(split['lagged3']['all']['n'], 2)
            self.assertEqual(split['lagged3']['omit_expansion']['n'], 1)
            branches[1][0] = truth[1]
            together = release.summarise(obs, truth, branches)
            self.assertTrue(together['case']['with_market_close'])
            obs[days[1]]['signs']['use'] = None
            with self.assertRaisesRegex(ValueError, 'Frozen retrospective case'):
                release.summarise(obs, truth, branches)

    def test_reduce_preserves_equal_month_weights(self):
        day = '2025-11'
        truth = np.array([0.2, log(1.2), 0.05, 0.3])
        obs = observation(day, truth)
        short = release.target(day, obs, np.tile(-truth, (64, 1)), truth)
        long = release.target(day, obs, np.tile(truth, (512, 1)), truth)
        aggregate = release.reduce([short['daily'], long['daily']])
        self.assertEqual(aggregate['all_close'], dict(support=1, mass=0.5))

    def test_public_validation_binds_catalogue_counts_and_case_nesting(self):
        public = dict(id=663, source='fixture', series={})
        series = {}
        for name, n, builds, opposite in zip(release.KEYS, release.LENGTHS, (11, 11, 11, 10),
                                              (4, 4, 1, 2), strict=True):
            table = dict(n=n, build=builds, opposite=opposite, mean_tons_cover=0, mean_cover=0,
                         **{k: dict(support=0, mass=0.) for k in
                            ('all_close', 'all_sign', 'tons_cover', 'cover', 'build_down')})
            series[name] = dict(all=table, omit_expansion=dict(table, n=n-2))
        series['case'] = dict(any=False, with_market=False, with_market_close=False, means=False)
        public['series'] = {'old': series, 'new': deepcopy(series)}
        with (patch.object(release, 'read', return_value={'id': 663}),
              patch.object(release, 'signature', return_value='fixture'),
              patch.object(release.capacity.joint, 'verify') as parent):
            self.assertEqual(release.verify(public), release.capacity.joint.release.hash_object(public))
            parent.assert_called_once()
            changed = deepcopy(public)
            changed['series']['new']['rolling3']['all']['opposite'] = 2
            with self.assertRaisesRegex(ValueError, 'Catalogue signs and calendar'):
                release.verify(changed)
            public['series']['new']['case']['with_market_close'] = True
            with self.assertRaisesRegex(ValueError, 'pre-identified counterexample'):
                release.verify(public)


if __name__ == '__main__':
    unittest.main()
