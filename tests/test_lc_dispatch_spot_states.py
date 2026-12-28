"""Synthetic #672 expectations on the four #668 histories."""
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_spot_states as states
from tests.test_lc_dispatch_titles_rows import arms


def inputs(j):
    d, s, a, a0 = arms(j)
    return (*d, *a[4:], *s[5:], *a0[7:]), s[4]


def terms(m, x, z, f):
    # Make incorrect replacement of the parent's original expected children
    # observable even when the old parent price itself did not change.
    n = len(x)
    if x.shape != (n, 27) or f['q'].shape != (8*n,):
        raise AssertionError('Expected a flat parent-major kernel')
    forecast = f['q'].reshape(n, 8).mean(1)
    return dict(expectation=forecast, other=z['spot']-forecast)


def extract(args, forest, term=terms):
    with patch.object(states.surprise, 'Forest', return_value=forest):
        return states.levels(*args, term)


class SpotStates(unittest.TestCase):
    def test_earlier_expectations_do_not_see_later_surprise_or_revocation(self):
        for j in (1, 2):
            args, forest = inputs(j)
            t, x, v, _, p, X, V, U, W, Z, Y = args
            calls = []
            def account(*values):
                calls.append(len(values[1]))
                return terms(*values)
            rows = extract(args, forest, account)
            self.assertEqual(tuple(rows), ('D', 'S', 'A', 'A0'))
            self.assertCountEqual(calls, [8**(j-1)]*2+[8**j]*4)
            for arm, paths, choices, i, allocate in (
                    ('D', x, v, j, t.allocation), ('S', U, W, 0, forest.allocation),
                    ('A', X, V, j, p.allocation), ('A0', Z, Y, 0, t.allocation)):
                prior, current = rows[arm]
                z = allocate(paths[i], choices[i])
                f = allocate(paths[i+1], choices[i+1])
                np.testing.assert_array_equal(current['q'], z['q'])
                np.testing.assert_array_equal(current['gate'], z['gate_out'])
                np.testing.assert_allclose(current['terms']['expectation'], f['q'].reshape(-1, 8).mean(1))
                np.testing.assert_allclose(current['previous_stock'], prior['plant_stock'])
                np.testing.assert_array_equal(current['previous_q'], prior['q'])
                for row in (prior, current):
                    self.assertTrue(all(row[k].shape == (8**j,) for k in states.FIELDS))
                    np.testing.assert_allclose(sum(row['terms'].values()), row['spot'])
                    np.testing.assert_allclose(row['q']+t.m.loss*row['previous_stock'],
                                               row['gate']+row['plant_stock'])
            for original, surprise in (('D', 'S'), ('A', 'A0')):
                expected = rows[original][1]['q'].reshape(-1, 8).mean(1)
                realized = rows[surprise][1]['q'].reshape(-1, 8).mean(1)
                self.assertGreater(np.max(abs(expected-realized)), .001)
                for arm in (original, surprise):
                    reported = rows[arm][0]['terms']['expectation']
                    np.testing.assert_allclose(reported, np.repeat(expected, 8))
                self.assertFalse(np.shares_memory(rows[original][0]['terms']['expectation'],
                                                  rows[surprise][0]['terms']['expectation']))

    def test_no_callback_reconstructs_earliest_stock_and_keeps_term_key_empty(self):
        args, forest = inputs(1)
        rows = extract(args, forest, None)
        m = args[0].m
        opening = args[1][0][0]
        old = (opening[19]-.75*opening[5])/.25
        for prior, current in rows.values():
            self.assertEqual((prior['terms'], current['terms']), ({}, {}))
            np.testing.assert_allclose(prior['previous_stock'],
                                       opening[18]+.25*opening[19]/m.loss+m.pickup_r*old)
        self.assertTrue((rows['S'][1]['defer'] > 0.).all())
        np.testing.assert_array_equal(rows['A0'][1]['defer'], np.zeros(8))

    def test_bad_additive_identity_rejected_per_node(self):
        args, forest = inputs(2)
        def incorrect(m, x, z, f):
            amount = z['spot'].copy()
            amount[:2] += [.01, -.01]
            return {'amount': amount}
        for bad in (incorrect, lambda *a: {}, lambda *a: {'wrong_shape': np.ones(1)}, 1):
            with self.assertRaises(ValueError):
                extract(args, forest, bad)

    def test_rejects_changed_inherited_states_and_repayment_before_forecast(self):
        for array, i, col in ((7, 0, 12), (9, 0, 25), (7, 1, 27), (5, 3, 27), (9, 1, 18)):
            args, forest = inputs(2)
            args[array][i][0, col] += .01
            with self.subTest(array=array, layer=i, column=col), self.assertRaises(ValueError):
                extract(args, forest)


if __name__ == '__main__':
    unittest.main()
