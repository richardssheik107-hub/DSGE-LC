"""Synthetic #526 checks of physical continuity and crossed terminal distances."""

from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from scripts.lc_evidence import delivery_inherited_depth as depth


def outcomes(n, p, q, h, premium=.03):
    return np.tile([p, q, h, premium], (n, 1))


def observation():
    return dict(spot=.02, primary=.01, steel=-.01, stock=-.02, basis=.01)


class NeutralTree:
    """A deterministic opening and two ordinary equal-probability branches."""

    depth = 5
    ns = 27
    m = SimpleNamespace(c0=SimpleNamespace(q=10.), p=SimpleNamespace(inventory_survival=.9), e=.2)

    @staticmethod
    def allocation(x, v):
        spot, q, stock, quote, deliveries = v[:, :5].T
        return dict(spot=spot, q=q, physical=stock, forward=quote,
                    inv=stock-2., client=np.ones(len(v)), earmarked=np.ones(len(v)),
                    physical_delivery=deliveries, ds=deliveries-1., due=np.ones(len(v)))

    @staticmethod
    def move(x, z):
        future = np.repeat(x[:, None, :], 8, axis=1)
        future[:, :, 4] = 8 * x[:, 4, None] + np.arange(8)
        return future


def simple_prefix():
    t = NeutralTree()
    parent = np.zeros((1, 27))
    parent[0, 18] = 20.
    x = [parent]
    for _ in range(2):
        x.append(t.move(x[-1], None).reshape(-1, t.ns))
    v = [np.zeros((len(row), 32)) for row in x]
    previous_stock = np.array([20.])
    for j, u in enumerate(v):
        u[:, 0] = 10. + j + np.arange(len(u)) / 200
        u[:, 1] = 4. + j
        u[:, 2] = 18. - j + np.arange(len(u)) / 300
        u[:, 3] = u[:, 0] * 1.05
        if j:
            previous_stock = np.repeat(previous_stock, 8)
        u[:, 4] = .9 * previous_stock + u[:, 1] - u[:, 2]
        previous_stock = u[:, 2]
    return t, x, v


class DeliveryInheritedDepth(unittest.TestCase):
    def test_same_eighteen_ordinary_pairs_as_523(self):
        pairs = depth.pairs()
        self.assertEqual(len(pairs), 18)
        self.assertEqual(pairs['2024-09'], '2024-08')
        for date in ('2024-08', '2025-05', '2026-03', '2026-04'):
            self.assertNotIn(date, pairs)

    def test_neutral_prefix_traverses_the_same_tree_without_resetting_stock(self):
        t, x, v = simple_prefix()
        first, inherited = depth.prefix_edges(t, dict(layer=0, opening=2.), x, v)
        self.assertEqual(first.shape, (8, 4))
        self.assertEqual(inherited.shape, (64, 4))
        np.testing.assert_allclose(first[:, 2], np.log(v[1][:, 2] / v[0][0, 2]))
        np.testing.assert_allclose(inherited[:, 2], np.log(v[2][:, 2] / np.repeat(v[1][:, 2], 8)))
        np.testing.assert_allclose(inherited[:, 3], np.log(1.05))
        x[2] = np.roll(x[2], 1, axis=0)
        with self.assertRaises(AssertionError):
            depth.prefix_edges(t, dict(layer=0, opening=2.), x, v)

    def test_reset_rows_preserve_all_eight_successors_and_current_basis(self):
        rows = []
        for j in range(8):
            row = dict(parent=0, branch=j)
            for side, level in [('p', 10.), ('c', 11. + j)]:
                row.update({f'{side}_{key}': level for key in depth.horizon.FIELDS})
                row[side + '_forward'] = level * 1.04
            rows.append(row)
        result = depth.reset_edge(rows)
        np.testing.assert_allclose(result[:, :3],
                                   np.repeat(np.log((11. + np.arange(8)) / 10.)[:, None], 3, axis=1))
        np.testing.assert_allclose(result[:, 3], np.log(1.04))
        with self.assertRaises(ValueError):
            depth.reset_edge(rows[::-1])

    def test_four_cells_share_same_complete_dates_and_keep_missing_cell_explicit(self):
        first, second = '2024-09', '2024-10'
        donor, middle = '2024-08', '2024-09'
        schedule = {first: donor, second: middle}
        cells = {
            4: ({d: outcomes(8, .1, -.1, -.1) for d in schedule},
                {d: outcomes(64, .1, .1, -.1) for d in schedule.values()}, {}),
            5: ({first: outcomes(8, .1, -.1, -.1)},
                {d: outcomes(64, -.1, -.1, .1) for d in schedule.values()}, {second: 'failed'}),
        }
        records = depth.evaluate(cells, schedule, {d: observation() for d in schedule})
        self.assertEqual(records[second]['missing'], {'reset_d5': 'failed'})
        self.assertEqual(records[first]['arms']['reset_d4']['steps_remaining'], 3)
        self.assertEqual(records[first]['arms']['inherited_d5']['steps_remaining'], 3)
        self.assertEqual(records[first]['arms']['inherited_d4']['steps_remaining'], 2)
        self.assertEqual(records[first]['arms']['reset_d5']['steps_remaining'], 4)
        result = depth.summarize(records)
        self.assertEqual((result['eligible'], result['complete']), (2, 1))
        self.assertEqual(result['missing']['reset_d5'], {'failed': 1})
        caps = result['outputs']['primary']['cells']
        self.assertEqual(caps['reset_d4']['mean_price_output']['up_down'], 1)
        self.assertEqual(caps['inherited_d4']['mean_price_output']['up_up'], 1)
        self.assertEqual(caps['inherited_d5']['unconditional_destocking'], 0.)
        self.assertEqual(caps['reset_d4']['unconditional_destocking'], 1.)
        self.assertEqual(depth.CONTRASTS['same_remaining_depth'], ('reset_d4', 'inherited_d5'))
        self.assertNotIn(('reset_d4', 'reset_d5'), depth.CONTRASTS.values())

    def test_no_complete_four_cell_sample_cannot_yield_frequency(self):
        date = '2024-09'
        records = depth.evaluate({d: ({}, {}, {'2024-08': 'failed', date: 'failed'}) for d in depth.DEPTHS},
                                 {date: '2024-08'}, {date: observation()})
        result = depth.summarize(records)
        self.assertEqual(result['complete'], 0)
        self.assertIsNone(result['outputs']['steel']['cells']['inherited_d5']['unconditional_destocking'])
        del records[date]['missing']['reset_d4']
        with self.assertRaisesRegex(ValueError, 'every crossed cell'):
            depth.summarize(records)

    def test_execution_from_git_is_refused_before_accessing_private_inputs(self):
        with (
            patch.object(depth, 'secure_code', side_effect=ValueError('non-Git copy')),
            patch.object(depth.b, 'vintages') as read,
        ):
            with self.assertRaisesRegex(ValueError, 'non-Git copy'):
                depth.run(None, None, None, 'A')
            read.assert_not_called()


if __name__ == '__main__':
    unittest.main()
