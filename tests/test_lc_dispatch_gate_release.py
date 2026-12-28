import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_gate_release as gate


def history(opening, picked, flexible):
    b, p, f = (np.asarray(x, dtype=float) for x in (opening, picked, flexible))
    g = p + f
    q = np.full_like(b, 1.4)
    loss = .01 * b
    closing = b + q - g - loss
    return np.column_stack((b, g, p, f, q, closing, loss))


def market_rows(ledger, price=.004, basis=.04):
    return np.column_stack((np.broadcast_to(price, len(ledger)), np.log(ledger[:, 4]),
                            np.log(ledger[:, 5] / ledger[:, 0]), np.broadcast_to(basis, len(ledger))))


class GateReleaseTests(unittest.TestCase):
    def test_directions_and_flexible_pickup_feasibility_are_branch_specific(self):
        ledger = history([.4, .4, 3., 3., 4., 9.], [.46, .4, .76, .44, .6, .6],
                         [.5, .4, .44, .76, .6, .6])
        market = market_rows(ledger, price=[.004, -.001, .004, .004, .004, .004],
                             basis=[.04, .04, .04, .065, .04, .04])
        truth = np.array([.004, .03, .15, .04])
        flags = gate.branch(ledger, market, truth)
        for key, expected in {
            'fixed': [1, 0, 0, 0, 0, 0],
            'raise_gate': [0, 1, 0, 0, 0, 0],
            'cut_gate': [0, 0, 1, 1, 1, 0],
            'impossible': [0, 0, 0, 0, 0, 1],
            'flex_only': [0, 1, 0, 1, 0, 0],
            'pick_only': [0, 1, 1, 0, 0, 0],
            'need_both': [0, 0, 0, 0, 1, 0],
            'cut_exceeds_flex': [0, 0, 1, 0, 1, 0],
            'cut_exceeds_pick': [0, 0, 0, 1, 1, 0],
            'quoted': [1, 0, 1, 0, 1, 1],
            'quoted_feasible': [1, 0, 1, 0, 1, 0],
            'quoted_fixed': [1, 0, 0, 0, 0, 0],
            'quoted_cut': [0, 0, 1, 0, 1, 0],
            'quoted_raise': [0, 0, 0, 0, 0, 0],
            'quoted_flex': [0, 0, 0, 0, 0, 0],
            'quoted_pick': [0, 0, 1, 0, 0, 0],
        }.items():
            with self.subTest(flag=key):
                self.assertEqual(flags[key].dtype, np.dtype(bool))
                np.testing.assert_array_equal(flags[key], expected)
        market[1, 0] = truth[0]
        recovered = gate.branch(ledger, market, truth)
        for key in ('quoted_raise', 'quoted_flex', 'quoted_pick'):
            self.assertTrue(recovered[key][1])
        np.testing.assert_array_equal(recovered['raise_gate'], flags['raise_gate'])

    def test_draining_one_component_to_zero_requires_a_closed_endpoint(self):
        ledger = history([1., 1., 1.], [.75, .75, .5], [.5, .5, .75])
        tested = dict(feasible=np.ones(3, dtype=bool), fixed=np.zeros(3, dtype=bool),
                      lo=np.full(3, -.7), hi=np.full(3, -.5),
                      lower_closed=np.ones(3, dtype=bool), upper_closed=np.array([True, False, False]))
        with patch.object(gate.bound, 'intervals', return_value=tested):
            flags = gate.branch(ledger, market_rows(ledger), np.array([.004, .03, .15, .04]))
        np.testing.assert_array_equal(flags['cut_gate'], [True, True, True])
        np.testing.assert_array_equal(flags['flex_only'], [True, False, True])
        np.testing.assert_array_equal(flags['pick_only'], [True, True, False])

    def test_original_dispatch_and_market_share_the_previous_output_scale(self):
        ledger = history([.4, .6], [.46, .52], [.5, .42])
        market = market_rows(ledger)
        truth = np.array([.004, .03, .15, .04])
        reference = gate.branch(ledger, market, truth)
        unit = np.array([16., 4.])[:, None]
        native_levels = ledger * unit
        scaled = gate.branch(native_levels / unit, market, truth)
        for key in reference:
            np.testing.assert_array_equal(scaled[key], reference[key])
        with self.assertRaises(AssertionError):
            gate.branch(native_levels, market, truth)

        for col in (1, 2, 4, 5, 6):
            with self.subTest(column=col):
                edited = ledger.copy()
                edited[0, col] += .02
                with self.assertRaises(AssertionError):
                    gate.branch(edited, market, truth)
        for col in (1, 2):
            quoted = market.copy()
            quoted[0, col] += .02
            with self.subTest(quote=col), self.assertRaises(AssertionError):
                gate.branch(ledger, quoted, truth)

    def test_full_and_build_summaries_use_equal_month_weights(self):
        regular = dict(a=np.zeros(64, dtype=bool), b=np.ones(64, dtype=bool))
        half = dict(a=np.arange(64) < 32, b=np.ones(64, dtype=bool))
        delayed = dict(a=np.ones(512, dtype=bool), b=np.arange(512) < 16)
        rows = [regular] * 20 + [half, delayed]
        self.assertEqual(gate.summary(rows), {'a': [2, 1, .068], 'b': [22, 21, .956]})
        self.assertEqual(gate.summary(rows[-11:]), {'a': [2, 1, .136], 'b': [11, 10, .912]})
        with self.assertRaises(ValueError):
            gate.summary(rows[:-1])
        with self.assertRaises(ValueError):
            gate.summary([*rows[:-1], {'a': delayed['a']}])
