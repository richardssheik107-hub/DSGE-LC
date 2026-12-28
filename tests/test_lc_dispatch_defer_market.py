import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_defer_market as market


def fixture():
    truth = np.tile([0.2, 0.3, 0.4, 0.5], (22, 1))
    reference, candidate = [], []
    for date, row in zip(market.DATES, truth, strict=True):
        _, layer = market.screen.market.market.opening(date)
        reference.append(np.tile(-row, (8**layer, 1)))
        candidate.append(np.tile(row, (8**layer, 1)))
    flags = {date: j < 6 for j, date in enumerate(market.DATES)}
    return truth, reference, candidate, flags


class DeferMarketTests(unittest.TestCase):
    def test_condition_means_keep_original_clock_and_sign_aggregation(self):
        truth, reference, candidate, flags = fixture()
        base = Path('private') / 'delivery'
        with (patch.object(market.screen.market.timing, 'private_flags', return_value=flags) as timing,
              patch.object(market, '_verify_baseline') as baseline):
            report = market.evaluate(base, truth, reference, candidate)
        timing.assert_called_once_with(base.parent)
        baseline.assert_called_once_with(report['conditional_means'], report['branches'])
        means = report['conditional_means']
        self.assertEqual(means['full']['direction_hits']['reference']['all'], 0)
        self.assertEqual(means['early']['direction_hits']['candidate']['all'], 6)
        self.assertEqual(means['full']['direction_hits']['candidate']['all'], 22)
        self.assertEqual([row['targets'] for row in means['leave_segment'].values()], [14, 8])
        self.assertEqual(means['leave_announcement']['relative_gain']['joint']['positive'], 21)
        payload = json.dumps(report, allow_nan=False)
        self.assertFalse(any(date in payload for date in market.DATES))

    def test_never_join_disjoint_branches_and_distinguish_stock(self):
        truth, reference, candidate, _ = fixture()
        for block, row in zip(candidate, truth, strict=True):
            block[...] = -row
            block[0] = [0.2, 0.3, -0.4, 0.5]
            block[1] = [-0.2, -0.3, 0.4, -0.5]
            block[2] = [0.211, 0.3, 0.4, 0.5]
        matches = market._opportunities(truth, reference, candidate)
        close = dict(zip(market.COLS, matches['close']['candidate_dates'], strict=True))
        direction = dict(zip(market.COLS, matches['sign']['candidate_dates'], strict=True))
        self.assertEqual(close, dict(P=22, Q=22, I=22, B=22, PQ=22, PI=0, PB=22,
                                     QI=22, QB=22, IB=22, PQB=22, PQIB=0))
        self.assertTrue(all(v == 22 for v in direction.values()))

    def test_mean_probability_weights_a_512_branch_date_once(self):
        truth, reference, candidate, _ = fixture()
        longest = next(j for j, block in enumerate(reference) if len(block) == 512)
        candidate = [row.copy() for row in reference]
        candidate[longest][...] = truth[longest]
        row = market._opportunities(truth, reference, candidate)['close']
        self.assertEqual(row['reference_dates'], [0] * len(market.COLS))
        self.assertEqual(row['gained_dates'], [1] * len(market.COLS))
        self.assertEqual(row['lost_dates'], [0] * len(market.COLS))
        np.testing.assert_array_equal(row['candidate_mass'], [1 / 22] * len(market.COLS))

    def test_rejects_missing_or_misplaced_branch_grids(self):
        truth, reference, candidate, _ = fixture()
        base = Path('unused')
        with self.assertRaisesRegex(ValueError, '22 paired targets'):
            market.evaluate(base, truth, reference[:-1], candidate)
        delayed = next(j for j, block in enumerate(reference) if len(block) == 512)
        regular = next(j for j, block in enumerate(reference) if len(block) == 64)
        candidate[delayed], candidate[regular] = candidate[regular], candidate[delayed]
        with self.assertRaisesRegex(ValueError, 'original branch grid'):
            market.evaluate(base, truth, reference, candidate)

    def test_baseline_must_match_both_public_anchors(self):
        truth, _, candidate, _ = fixture()
        branches = market._opportunities(truth, candidate, candidate)
        means = {'full': {'direction_hits': {'reference': dict.fromkeys(market.released.FIELDS, 22)}}}
        earlier_means = {'markets': {'i1_near': {'both': {'markets': {'steel': {'hits': [22] * 5}}}}}}
        earlier_branches = {'series': {'both_i1_near': {'all': {
            'support': [[22] * len(market.screen.COLS) for _ in range(4)],
            'mass': [[22.0] * len(market.screen.COLS) for _ in range(4)],
        }}}}
        with (patch.object(market, 'read', side_effect={market.released.PUBLIC: earlier_means,
                                                      market.screen.PUBLIC: earlier_branches}.__getitem__),
              patch.object(market.released, 'verify') as release_check,
              patch.object(market.screen, 'verify') as branch_check):
            market._verify_baseline(means, branches)
            release_check.assert_called_once_with(earlier_means)
            branch_check.assert_called_once_with(earlier_branches)
            earlier_branches['series']['both_i1_near']['all']['support'][2][1] = 21
            with self.assertRaisesRegex(ValueError, 'published #653 support'):
                market._verify_baseline(means, branches)
            earlier_means['markets']['i1_near']['both']['markets']['steel']['hits'][1] = 21
            with self.assertRaisesRegex(ValueError, 'published #608 steel direction counts'):
                market._verify_baseline(means, branches)


if __name__ == '__main__':
    unittest.main()
