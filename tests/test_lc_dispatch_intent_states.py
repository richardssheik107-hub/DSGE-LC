"""Synthetic producer and route panels on the #672 calendar."""
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_intent_states as states
from tests.test_lc_dispatch_spot_states import inputs


def example(j):
    args, forest = inputs(j)
    for owner in (args[0], args[4], forest):
        def allocation(x, v, original=owner.allocation):
            z = original(x, v)
            # Distinguish the producer from workers, downstream and financial agents.
            z['consumption'] = np.column_stack((z['spot'], 2.+z['q'], 4.+z['c'], 7.+z['q']))
            return z
        owner.allocation = allocation
    return args, forest


class IntentStates(unittest.TestCase):
    def test_unchanged_spot_columns_and_original_order_for_both_dates(self):
        for j in (1, 2):
            args, forest = example(j)
            t, x, v, _, prob, X, V, U, W, Z, Y = args
            with patch.object(states.spot.surprise, 'Forest', return_value=forest):
                reference = states.spot.levels(*args)
                rows = states.levels(*args)
            self.assertEqual(tuple(rows), ('D', 'S', 'A', 'A0'))
            parent_d = t.allocation(x[j-1], v[j-1])
            parent_a = prob.allocation(X[j-1], V[j-1])
            self.assertFalse(np.array_equal(parent_a['forward'], parent_d['forward']))
            for arm, parent, current in (
                    ('D', parent_d, t.allocation(x[j], v[j])),
                    ('S', parent_d, forest.allocation(U[0], W[0])),
                    ('A', parent_a, prob.allocation(X[j], V[j])),
                    ('A0', parent_a, t.allocation(Z[0], Y[0]))):
                for i, z in enumerate((parent, current)):
                    result = rows[arm][i]
                    self.assertEqual(tuple(result), states.FIELDS)
                    self.assertTrue(all(a.shape == (8**j,) for a in result.values()))
                    for k in states.spot.FIELDS:
                        np.testing.assert_array_equal(result[k], reference[arm][i][k])
                    for k in ('producer', 'forward', *states.ROUTES):
                        raw = z['consumption'][:, 1] if k == 'producer' else z[k]
                        np.testing.assert_array_equal(result[k], raw if i else np.repeat(raw, 8))
                    np.testing.assert_allclose(result['q'], sum(result[k] for k in states.ROUTES))
            for first, second in (('D', 'S'), ('A', 'A0')):
                for k in states.FIELDS:
                    left, right = rows[first][0][k], rows[second][0][k]
                    np.testing.assert_array_equal(left, right)
                    self.assertFalse(np.shares_memory(left, right))

    def test_spliced_opening_and_incorrect_repayment_rejected(self):
        for pos, layer, column in ((7, 0, 12), (9, 0, 25), (7, 1, 27), (5, 3, 27), (9, 1, 18)):
            args, forest = example(2)
            args[pos][layer][0, column] += .01
            with self.subTest(pos=pos, layer=layer), \
                    patch.object(states.spot.surprise, 'Forest', return_value=forest), \
                    self.assertRaises(ValueError):
                states.levels(*args)

    def test_invalid_producer_quote_or_route_not_averaged_out(self):
        for key in ('consumption', 'forward', 'q_mica'):
            args, forest = example(1)
            original = forest.allocation
            def corrupt(x, v):
                z = original(x, v)
                if v.shape[1] == 33:
                    if key == 'consumption':
                        z[key][0, 1] = 0.
                    elif key == 'forward':
                        z[key][-1] = np.nan
                    else:
                        z[key][:2] += [.1, -.1]
                return z
            forest.allocation = corrupt
            with self.subTest(key=key), patch.object(states.spot.surprise, 'Forest', return_value=forest), \
                    self.assertRaises(ValueError):
                states.levels(*args)


if __name__ == '__main__':
    unittest.main()
