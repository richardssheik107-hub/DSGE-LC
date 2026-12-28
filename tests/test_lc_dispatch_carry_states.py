"""Synthetic #676 paths, including distinct future addresses and repayment dates."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_carry_states as carry, dispatch_intent_states as intent
from tests.test_lc_dispatch_intent_states import example


def inputs(j):
    args, forest = example(j)
    for owner in (args[0], args[4], forest):
        def allocate(x, v, original=owner.allocation):
            z = original(x, v)
            # Distinguish siblings and parents, including a genuine zero charge.
            z['U'] = np.arange(len(x), dtype=float)/1000.
            return z
        owner.allocation = allocate
    return args, forest


class CarryStates(TestCase):
    def test_all_three_dates_and_flat_successor_order(self):
        for j in (1, 2):
            args, forest = inputs(j)
            t, x, v, _, p, X, V, U, W, Z, Y = args
            with patch.object(carry.spot.surprise, 'Forest', return_value=forest):
                reference = intent.levels(*args)
                rows = carry.levels(*args)
            self.assertEqual(tuple(rows), ('D', 'S', 'A', 'A0'))
            n = 8**j
            for arm, allocate, states, controls, child in (
                    ('D', t.allocation, x, v, j+1), ('S', forest.allocation, U, W, 1),
                    ('A', p.allocation, X, V, j+1), ('A0', t.allocation, Z, Y, 1)):
                prior, target, future = rows[arm]
                for i, date in enumerate((prior, target)):
                    self.assertEqual(tuple(date), carry.FIELDS)
                    for k, a in date.items():
                        self.assertEqual(a.shape, (n,))
                        if k != 'U':
                            np.testing.assert_array_equal(a, reference[arm][i][k])
                np.testing.assert_array_equal(prior['U'], np.repeat(np.arange(n//8)/1000., 8))
                np.testing.assert_array_equal(target['U'], np.arange(n)/1000.)
                physical = allocate(states[child], controls[child])
                self.assertEqual(tuple(future), carry.FUTURE)
                for key, values in future.items():
                    self.assertEqual(values.shape, (8*n,))
                    expected = physical['consumption'][:, 1] if key == 'producer' else physical[key]
                    np.testing.assert_array_equal(values.reshape(n, 8), expected.reshape(n, 8))
            for arm, other in (('D', 'S'), ('A', 'A0')):
                for key in carry.FIELDS:
                    a, b = rows[arm][0][key], rows[other][0][key]
                    np.testing.assert_array_equal(a, b)
                    self.assertFalse(np.shares_memory(a, b))
                self.assertTrue(np.any(rows[arm][2]['producer'] != rows[other][2]['producer']))

    def test_rejects_changed_inherited_states_or_missed_repayment(self):
        for seq, i, col in ((7, 0, 12), (9, 0, 25), (7, 1, 27), (5, 3, 27), (9, 1, 18)):
            args, forest = inputs(2)
            args[seq][i][-1, col] += .02
            with self.subTest(seq=seq, i=i, col=col), \
                    patch.object(carry.spot.surprise, 'Forest', return_value=forest), \
                    self.assertRaises(ValueError):
                carry.levels(*args)

    def test_bad_single_successor_cannot_be_averaged_out(self):
        for name in ('consumption', 'spot', 'U'):
            args, forest = inputs(1)
            original = forest.allocation
            def corrupt(x, v):
                z = original(x, v)
                if x.shape[1] == 28:
                    if name == 'consumption':
                        z[name][-1, 1] = 0.
                    else:
                        z[name][-1] = -.01
                return z
            forest.allocation = corrupt
            with self.subTest(name=name), patch.object(carry.spot.surprise, 'Forest', return_value=forest), \
                    self.assertRaises(ValueError):
                carry.levels(*args)
