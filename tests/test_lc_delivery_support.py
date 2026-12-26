"""Synthetic pairing and support checks for #501."""
from itertools import product
from pathlib import Path
import unittest
from tests.lc_live_highs import setUpModule  # Isolate SciPy's process-wide HiGHS scheduler.
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_support as support


ORDINARY = '2025-01'
EARLY = '2026-02'
DELAYED = '2026-03'
POLICY = (1, 'free')
OTHER = (3, 'near')


def meta(date):
    opening = '2024-11' if date == ORDINARY else '2025-12'
    return dict(section='book', opening_month=opening, layer=int(date == DELAYED))


def packet(date, candidate, outcomes):
    metadata = meta(date)
    count, _ = support.news.shape(date, candidate)
    width = 8 ** metadata['layer']
    table = []
    for p, b in product(range(count), range(8)):
        q, stock = outcomes[p % len(outcomes)]
        table.append(dict(date=date, opening_month=metadata['opening_month'], layer=metadata['layer'],
                          parent=p, branch=b, root_pair=p // width,
                          p_q=1., p_planned=1., p_physical=1., p_spot=10., p_forward=10.,
                          p_inv=.9, p_earmarked=.1, p_client=0.,
                          c_q=q, c_physical=stock, c_spot=10., c_forward=10.,
                          c_inv=stock - .1, c_earmarked=.1, c_client=0.))
    return table


def truth():
    point = np.array([[1., 1., 1.1, 0.]])
    return {variant: point for variant in support.parent.VARIANTS}


class DeliverySupport(unittest.TestCase):
    def test_rejects_relabelled_date_layer_opening_duplicate_and_missing_pair(self):
        d = DELAYED
        calendar = {d: meta(d)}
        complete = packet(d, True, [(1., 1.)])
        support.scored_family(calendar, {d: complete}, {})
        changes = [
            {'date': EARLY}, {'layer': 0}, {'opening_month': '2026-01'},
            {'root_pair': 0}, {'parent': 62},
        ]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                support.scored_family(calendar, {d: [*complete[:-1], dict(complete[-1], **change)]}, {})
        with self.assertRaises(ValueError):
            support.scored_family(calendar, {d: complete[:-64]}, {})

    def test_one_missing_opening_pair_counts_both_layers(self):
        calendar = {date: meta(date) for date in (EARLY, DELAYED)}
        support.scored_family(calendar, {}, {EARLY: 8, DELAYED: 64})
        for bad in ({EARLY: 8}, {EARLY: 7, DELAYED: 64}, {EARLY: 8, DELAYED: 128},
                    {EARLY: 8, DELAYED: 0}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                support.scored_family(calendar, {}, bad)

    def test_no_cross_policy_pool_and_no_optimized_physical_mean(self):
        d = ORDINARY
        calendar = {d: meta(d)}
        y = {d: truth()}
        low, high = [(.9, .8)], [(1.3, 1.2)]
        regions = {}
        for policy, levels in ((POLICY, low), (OTHER, high)):
            old = {d: packet(d, False, levels)}
            new = {d: packet(d, True, levels)}
            bounds = []
            result = support.compare(policy, calendar, y, old, new, {}, [], bounds, [])
            regions[policy] = result['book']['tests']['point']['envelope']['joint']
            self.assertEqual(len({row['policy'] for row in bounds}), 1)
        for result in regions.values():
            self.assertEqual((result['both_outside'], result['newly_inside']), (1, 0))
        # A loose convex hull can interpolate the two outcomes. The fixed
        # physical mean gives the one lower parent exactly one eighth.
        mixed = packet(d, True, low + high * 7)
        counts = support.summaries()
        support.score_pair(y[d], packet(d, False, low), mixed, {}, [], [], counts)
        self.assertEqual(counts['point']['envelope']['joint']['newly_inside'], 1)
        self.assertEqual(counts['point']['equal_weight']['joint']['both_outside'], 1)

    def test_no_scoring_for_missing_date_and_all_shortfalls_remain_visible(self):
        d = ORDINARY
        status, bounds, means = [], [], []
        results = support.compare(
            POLICY, {d: meta(d)}, {d: truth()}, {d: packet(d, False, [(1., 1.)])},
            {}, {d: 8}, status, bounds, means,
        )
        self.assertEqual(results['book']['paired'], 0)
        self.assertEqual((status[0]['missing_compressed'], status[0]['missing_expanded']), (8, 32))
        self.assertEqual((bounds, means), ([], []))

    def test_untrusted_489_callback_and_unbound_495_callback_are_rejected(self):
        for family in (489, 495):
            with self.subTest(family=family), self.assertRaisesRegex(ValueError, 'trusted #495'):
                support.run(None, None, 'B', None, family=family, callback=lambda *args: ({}, {}))

    def test_trusted_callback_binds_file_hash_and_preserves_policy_identity(self):
        d = ORDINARY
        calendar = {d: meta(d)}
        good = {d: packet(d, True, [(1.1, 1.)])}
        old = {d: packet(d, False, [(.9, .8)])}
        calls = []

        def callback(ix, mode):
            calls.append((ix, mode))
            return (good, {}) if (ix, mode) == POLICY else ({}, {d: 64})

        def finish(dest, result, tables):
            self.assertEqual(len(tables['status.csv']), 2)
            self.assertEqual({row['policy'] for row in tables['bounds.csv']}, {'i1_free_d4'})
            return result

        binding = Path('closure_audit_input.json')
        with (
            patch.object(support, 'opening_calendar', return_value=calendar),
            patch.object(support.parent, 'observed', return_value={d: truth()}),
            patch.object(support, 'neutral', return_value=(old, {})),
            patch.object(support.ARRIVAL, 'keys', return_value=[POLICY, OTHER]),
            patch.object(support, 'digest', return_value='hash'),
            patch.object(support, 'private_directory', return_value=None),
            patch.object(support, 'fingerprints', return_value={}),
            patch.object(support, 'finish', side_effect=finish),
        ):
            result = support.run(None, None, 'A', None, family=495, callback=callback, inputs=[binding])
        self.assertEqual(calls, [POLICY, OTHER])
        self.assertEqual(result['input_sha256'], {str(binding.resolve()): 'hash'})
        self.assertEqual(result['scores']['i1_free_d4']['book']['paired'], 1)
        self.assertEqual(result['scores']['i3_near_d4']['book']['paired'], 0)

    def test_489_checks_same_neutral_and_first_innovation_rule_before_reading_rows(self):
        d = ORDINARY
        calendar = {d: meta(d)}
        receipt = {'cases': [dict(ix=POLICY[0], mode=POLICY[1], setting='wrong') for _ in range(8)]}
        with (
            patch.object(support, 'opening_calendar', return_value=calendar),
            patch.object(support.parent, 'observed', return_value={d: truth()}),
            patch.object(support, 'neutral', return_value=({}, {'book': {'actual_rule': 'neutral'}})),
            patch.object(support.ARRIVAL, 'keys', return_value=[POLICY]),
            patch.object(support.news, 'arrival_receipt', return_value=receipt),
            patch.object(support.ARRIVAL, 'observations') as read_rows,
        ):
            with self.assertRaisesRegex(ValueError, 'Same signed neutral'):
                support.run(None, None, 'A', None, archive=Path('first-archive'))
            read_rows.assert_not_called()


if __name__ == '__main__':
    unittest.main()
