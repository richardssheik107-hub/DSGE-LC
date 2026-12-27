"""Synthetic seller buffers. No real receipts or re-solving."""
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_floor_bound as m


def levels():
    # tau=advance=.5, survival=1 and due=4 give a one-unit full floor.
    return [(np.full(8**max(j, 0), 1.1), np.full(8**max(j, 0), 4.)) for j in range(-1, 5)]


def inspect(tree, j=1):
    return m.inspect(tree, j, 1., .5, .5)


class FloorTests(unittest.TestCase):
    def test_same_stock_no_double_counting(self):
        free = np.array([.25, .5, 1., 1.5])
        due = np.full(4, 2.)
        cap, status = m.screen(free, due, .5, .5, .5)
        np.testing.assert_allclose(cap, free)
        np.testing.assert_array_equal(status, [[0,-1,-1], [1,0,-1], [1,1,0], [1,1,1]])
        np.testing.assert_array_equal(free, [.25, .5, 1., 1.5])
        np.testing.assert_array_equal(due, np.full(4, 2.))

    def test_uncovered_seller_share_and_band(self):
        x = np.array([.5-2*m.EPS, .5-.5*m.EPS, .5+.5*m.EPS, .5+2*m.EPS])
        _, status = m.screen(x, np.ones(4), .5, 0., .5)
        np.testing.assert_array_equal(status[:,1], [-1, 0, 0, 1])
        with self.assertRaises(ValueError):
            m.screen(x, np.zeros(4), 1., .5, .5)
        with self.assertRaises(ValueError):
            m.screen(x, np.ones(4), 0., .5, .5)

    def test_first_touch_with_siblings_and_later_repeats(self):
        tree = levels()
        tree[2][0][0] = .2
        tree[3][0][:9] = .1  # eight descended from the same earlier breach
        tree[5][0][:] = 0.
        rows = inspect(tree)
        self.assertEqual([z['role'] for z in rows],
                         ['inherited', 'parent', 'target', 'other_dynamic', 'other_dynamic', 'terminal'])
        self.assertEqual(rows[2]['first'][0], 512)
        self.assertEqual(rows[3]['first'][0], 64)
        self.assertEqual(rows[5]['first'][0], 4096-512-64)
        self.assertEqual(rows[5]['first_dynamic'][0], 0)

    def test_inherited_and_dynamic_first_hits_are_separate(self):
        tree = levels()
        tree[0][0][:] = .5
        tree[1][0][:] = .75
        rows = inspect(tree, 2)
        self.assertEqual([z['role'] for z in rows],
                         ['inherited', 'other_dynamic', 'parent', 'target', 'other_dynamic', 'terminal'])
        np.testing.assert_array_equal(rows[0]['first'], [0,4096,4096])
        np.testing.assert_array_equal(rows[1]['first'], [0,0,0])
        np.testing.assert_array_equal(rows[1]['first_dynamic'], [0,0,4096])

    def test_terminal_only_failure_does_not_contaminate_dynamic(self):
        tree = levels()
        tree[5][0][0] = .5
        ordinary, delayed = inspect(tree), inspect(tree, 2)
        entries = {(d,k):delayed if d == m.lag.DAYS[-1] else ordinary
                   for d in m.lag.DAYS for k in range(8)}
        result = m.summary(entries)
        dynamic, terminal = (result['stages'][key] for key in ('dynamic', 'terminal'))
        self.assertEqual(dynamic['full']['touch_targets'], 0)
        self.assertEqual(terminal['full']['touch_targets'], 22)
        self.assertEqual(terminal['half']['boundary'], 176)
        self.assertEqual(terminal['full']['violation_pairs'], 176)
        self.assertEqual(terminal['full']['first_leaves'], 176)
        self.assertEqual(terminal['full']['covered'], 176*4095)
        self.assertEqual(terminal['median_supported'], 1.1)
        self.assertEqual(terminal['min_supported'], .5)
        self.assertEqual(result['stages']['target']['nodes'], 21*64+512)

    def test_target_due_uses_current_and_prior_order(self):
        class Tree:
            prob = np.full(8, .125)
            m = SimpleNamespace(loss=.9, p=SimpleNamespace(inventory_survival=.9),
                                positive_anchor=np.ones(24), qref=.5, late=.25)

            def allocation(self, x, v):
                return dict(inv=np.full(len(x), .5), due_next=np.full(len(x), 1.25))
        x = [np.zeros((8**k,27)) for k in range(5)]
        v = [np.zeros((8**k,32)) for k in range(5)]
        for state in x:
            state[:, 5] = 2.
            state[:, 18:20] = [.5, 1.25]
        x[0][0, 19] = 1.4
        balances = list(m.balances(Tree(), x, v))
        self.assertEqual(balances[0][1][0], 1.4)
        self.assertEqual(balances[1][1][0], 1.25)
        x[2][0, 19] = 1.4
        with self.assertRaisesRegex(ValueError, 'obligation'):
            list(m.balances(Tree(), x, v))
