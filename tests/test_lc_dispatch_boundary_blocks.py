import unittest
from types import SimpleNamespace

import numpy as np

from scripts.lc_evidence import dispatch_boundary_blocks as blocks


class BlockSubsetTests(unittest.TestCase):
    def setUp(self):
        self.x = [np.arange(8**j, dtype=np.int32)[:, None] for j in range(7)]
        self.v = [a + 1000000 for a in self.x]
        self.indices = [9, 10, 73, 209]

    def test_selected_ancestors_have_all_siblings_in_original_order(self):
        expected = [
            [self.indices],
            [[1, 9, 26], [*range(8, 16), *range(72, 80), *range(208, 216)]],
            [[0, 1, 3], [*range(16), *range(24, 32)], [*range(128), *range(192, 256)]],
        ]
        for depth, levels in enumerate(expected):
            with self.subTest(depth=depth):
                x, v = blocks.subset(self.x, self.v, self.indices, depth)
                self.assertEqual(len(x), depth+1)
                self.assertEqual(len(v), depth+1)
                for a, b, row in zip(x, v, levels, strict=True):
                    np.testing.assert_array_equal(a[:, 0], row)
                    np.testing.assert_array_equal(b[:, 0], np.array(row)+1000000)

    def test_subsets_are_independent_copies(self):
        x, v = blocks.subset(self.x, self.v, self.indices, 2)
        same_x, same_v = blocks.subset(self.x, self.v, self.indices, 2)
        for j, (a, b) in enumerate(zip(x, v, strict=True), start=4):
            self.assertFalse(np.shares_memory(a, self.x[j]))
            self.assertFalse(np.shares_memory(b, self.v[j]))
            a[0, 0], b[0, 0] = -1, -2
            self.assertGreaterEqual(same_x[j-4][0, 0], 0)
            self.assertGreaterEqual(same_v[j-4][0, 0], 1000000)

    def test_rejects_invalid_address_lists_depths_and_incomplete_tree(self):
        for indices, depth in (([], 0), ([9, 9], 1), ([10, 9], 2), ([-1], 0), ([8**6], 1),
                               ([9], -1), ([9], 3)):
            with self.subTest(indices=indices, depth=depth), self.assertRaisesRegex(ValueError, 'address list'):
                blocks.subset(self.x, self.v, indices, depth)
        with self.assertRaisesRegex(ValueError, 'address list'):
            blocks.subset(self.x[:-1], self.v, self.indices, 2)


class LeafToy:
    m = SimpleNamespace(p=SimpleNamespace(debt_floors=(0.,)))

    def __init__(self, step_multiplier):
        self.step_multiplier = step_multiplier

    def allocation(self, x, v):
        return dict(next_bonds=np.full((len(x), 1), .125))

    def residual(self, x, v, scaled=True):
        return v.copy()

    def measure(self, x, v):
        peak = float(abs(v[0]).max())
        return dict(limit=peak, merit=peak, raw=[peak], score=[peak])

    def eliminate(self, x, v):
        return -self.step_multiplier*v[0]

    def trial(self, x, v, step, alpha):
        return x, [v[0]+alpha*step]


class BlockSolveTests(unittest.TestCase):
    def test_solves_isolated_feasible_leaves_with_original_stopping_rule(self):
        x, v = [np.zeros((2, 1))], [np.zeros((2, 32))]
        v[0][:, 10] = [.125, -.25]
        for mult, expected_step, full_peak in ((1., 1., 0.), (2., .5, .25)):
            with self.subTest(step_multiplier=mult):
                result = blocks.solve(LeafToy(mult), x, v)
                self.assertEqual(result['initial'], .25)
                self.assertEqual(result['steps'], [expected_step])
                self.assertEqual(result['stop'], 'internal')
                self.assertEqual(result['first_full']['limit'], full_peak)
                self.assertEqual(result['final'], dict(limit=0., peak_at=None, dynamic_min=None,
                                                      leaf_min=.125, bound=0))
        np.testing.assert_array_equal(v[0][:, 10], [.125, -.25])

    def test_already_feasible_has_no_trial(self):
        result = blocks.solve(LeafToy(1.), [np.zeros((1, 1))], [np.zeros((1, 32))])
        self.assertEqual(result['steps'], [])
        self.assertIsNone(result['first_full'])
        self.assertEqual(result['stop'], 'internal')
