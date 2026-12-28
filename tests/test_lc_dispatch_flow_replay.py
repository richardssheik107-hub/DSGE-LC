import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_flow_replay as replay
from scripts.lc_evidence import dispatch_joint_trace as trace
from tests.test_lc_dispatch_joint_trace import example


def twins(j, pickup):
    t, x, v, parents, now, children = example(j, pickup)
    t.m.tau = .5
    for i, parent in enumerate(now):
        x[j + 1][8 * i:8 * (i + 1), [4, 5, 17, 18, 19]] = [
            parent[k] for k in ('q', 'c', 'planned', 'inv', 'due_next')]
    x[j + 1][:, 3] = .1
    v[j + 1][:, 0] = np.arange(len(children))
    full = np.repeat(x[j + 1], 2, axis=0).reshape(8**j, 16, 27)
    full[:, ::2, 3] = -.1
    allocation = t.allocation
    low_only = {}

    def recover(states, controls):
        if len(states) != full.shape[0] * 16:
            return allocation(states, controls)
        indices = controls[:, 0].astype(int)
        rows = {key: np.array([children[i][key] for i in indices]) for key in children[0]}
        for (key, row), delta in low_only.items():
            rows[key][2 * row] += delta
        return rows

    t.allocation = recover
    t.m.successors = lambda state, alloc: full.copy()
    return t, x, v, children, full, low_only


class FlowReplayTests(unittest.TestCase):
    def test_rebuilds_both_horizons_and_original_rows(self):
        for j, pickup in ((1, 0.), (2, .09375)):
            with self.subTest(layer=j, pickup=pickup):
                t, x, v, _, full, _ = twins(j, pickup)
                current, following = trace.next_flows(t, x, v, j)
                with patch.object(replay.clock.path.timed, 'transition', return_value=full):
                    rows, peak = replay._pair(t, x, v, j)
                self.assertEqual(rows.shape, (8**j, replay.WIDTH))
                self.assertLess(peak, 1.e-12)
                np.testing.assert_allclose(rows[:, replay.FLOW_END:replay.CURRENT_END], current, atol=1.e-12, rtol=0)
                np.testing.assert_allclose(rows[:, replay.CURRENT_END:], following, atol=1.e-12, rtol=0)

    def test_rejects_equal_and_opposite_pickup_errors_before_mean(self):
        t, x, v, children, full, _ = twins(2, .09375)
        _, original = trace.next_flows(t, x, v, 2)
        children[0]['picked'] += .04
        children[1]['picked'] -= .04
        _, amended = trace.next_flows(t, x, v, 2)
        np.testing.assert_allclose(original, amended, atol=1.e-12, rtol=0)
        with (patch.object(replay.clock.path.timed, 'transition', return_value=full),
              self.assertRaisesRegex(ValueError, 'dated pickup and order balance')):
            replay._pair(t, x, v, 2)

    def test_rejects_unbalanced_flexible_delivery_without_a_contrast_change(self):
        t, x, v, children, full, _ = twins(2, .09375)
        _, original = trace.next_flows(t, x, v, 2)
        for child in children:
            child['ds'] += .5
            child['gate_out'] += .5
        _, amended = trace.next_flows(t, x, v, 2)
        np.testing.assert_allclose(trace.paired(original), trace.paired(amended), atol=1.e-12, rtol=0)
        with (patch.object(replay.clock.path.timed, 'transition', return_value=full),
              self.assertRaisesRegex(ValueError, 'warehouse titles and physical gate')):
            replay._pair(t, x, v, 2)

    def test_rejects_a_branch_outside_the_eight_archived_representatives(self):
        t, x, v, _, full, low_only = twins(1, 0.)
        low_only['q_mica', 0] = .1
        trace.next_flows(t, x, v, 1)
        with (patch.object(replay.clock.path.timed, 'transition', return_value=full),
              self.assertRaisesRegex(ValueError, 'production batches and routes')):
            replay._pair(t, x, v, 1)

    def test_archive_mechanism_is_recomputed_in_date_order(self):
        months = [np.zeros((64, replay.WIDTH)) for _ in range(22)]
        first = replay.FLOW_END + trace.MEASURES.index('logspot')
        later = replay.CURRENT_END + trace.MEASURES.index('logspot')
        months[0][4::8, first] = .4
        months[-1][4::8, later] = -.8
        result = replay._mechanism(months, .09375)
        self.assertAlmostEqual(result[0]['average']['logspot'], .1 / 22)
        self.assertAlmostEqual(result[1]['average']['logspot'], -.2 / 22)
        self.assertEqual(result[0]['positive']['logspot'], 1)
        self.assertEqual(result[1]['negative']['logspot'], 1)

    def test_full_public_count_schema_and_missing_tree_rejection(self):
        dates = replay.market.DATES
        layers = [replay.market.market.opening(d)[1] - 1 for d in dates]
        truth = np.zeros((22, 4))
        months = [np.zeros((8**(j + 1), replay.WIDTH)) for j in layers]
        series = {f'{arm}_{rule}': months for arm in replay.clock.ARMS for rule in replay.clock.inputs.RULES}
        signed = dict(series={key: dict(mechanism=replay._mechanism(months, 0.)) for key in series})

        def cases(base, root, rule):
            for date, j in zip(dates, layers, strict=True):
                for k in range(8):
                    yield date, k, j, None, (None, None), (None, None)

        def build(t, x, v, j):
            return np.zeros((8**j, replay.WIDTH)), 0.

        with (patch.object(replay, 'read', return_value=signed), patch.object(trace, 'verify'),
              patch.object(replay.clock.inputs, 'generate', side_effect=cases),
              patch.object(replay.clock.path, 'extract'), patch.object(replay.market.model, 'installed'),
              patch.object(replay, '_pair', side_effect=build)):
            report = replay.verify(None, None, truth, series)
        self.assertEqual(report, dict(arms=8, months=22, trees=1408, roots=14848, children=237568, error=0.))
        with (patch.object(replay, 'read', return_value=signed), patch.object(trace, 'verify'),
              patch.object(replay.clock.inputs, 'generate', return_value=(entry for entry in ())),
              self.assertRaisesRegex(ValueError, 'Missing signed opening tree')):
            replay.verify(None, None, truth, series)
