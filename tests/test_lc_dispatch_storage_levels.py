"""#682 synthetic terminal decisions, collateral twins and dated stock balances."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_storage_levels as storage
from tests.test_lc_dispatch_intent_states import example


def inputs(j):
    args, forest = example(j)
    m = args[0].m
    m.p = SimpleNamespace(inventory_survival=m.loss, shock_scales=(1., 1., 1., 1.))
    m.prob, m.eps = np.full(16, 1./16), storage.SIGNS.copy()
    m.share, m.u = .32, 1.5
    for owner in (args[0], args[4], forest):
        def allocate(x, v, original=owner.allocation):
            z = original(x, v)
            fresh = z['batch_new']-z['client']-z['earmarked']
            z['hurry'] = np.maximum(m.share*(z['ds']+fresh)-m.loss*x[:, 18], 0.)
            z['U'] = m.u*z['hurry']
            return z
        owner.allocation = allocate
    return args, forest


def run(args, forest):
    with patch.object(storage.spot.surprise, 'Forest', return_value=forest):
        return storage.levels(*args)


class StorageLevels(TestCase):
    def test_every_layer_through_distinct_actual_leaves(self):
        for j in (1, 2):
            args, forest = inputs(j)
            t, x, v, _, prob, X, V, U, W, Z, Y = args
            for k, controls in enumerate((v, W, V, Y), 1):
                controls[-1][:, 2] += .02*k
                controls[-1][:, 3] += .03*k
            rows = run(args, forest)
            self.assertEqual(tuple(rows), ('D', 'S', 'A', 'A0'))
            for name, states, controls, allocate in (
                    ('D', x[j:], v[j:], t.allocation), ('S', U, W, forest.allocation),
                    ('A', X[j:], V[j:], prob.allocation), ('A0', Z, Y, t.allocation)):
                self.assertEqual(len(rows[name]), 5-j)
                for i, (s, u, row) in enumerate(zip(states, controls, rows[name], strict=True)):
                    original = allocate(s, u)
                    self.assertEqual(tuple(row), storage.FIELDS)
                    for field, a in row.items():
                        self.assertEqual(a.shape, (8**(j+i),))
                        expected = dict(original, prior=s[:, 18], producer=original['consumption'][:, 1])
                        np.testing.assert_array_equal(a, expected[field])
                    if i:
                        np.testing.assert_array_equal(row['prior'], np.repeat(rows[name][i-1]['inv'], 8))
                self.assertEqual(len(rows[name][-1]['q']), 4096)
            self.assertEqual(len({a[-1]['inv'][0] for a in rows.values()}), 4)

    def test_hidden_low_collateral_leaf_changes_producer_consumption(self):
        args, forest = inputs(2)
        original = forest.allocation
        def corrupt(s, u):
            z = original(s, u)
            if len(s) == 8192:
                z['consumption'][s[:, 3] < 0., 1] += .01
            return z
        forest.allocation = corrupt
        with self.assertRaises(ValueError):
            run(args, forest)

    def test_repeated_positive_states_cannot_replace_native_twins(self):
        args, forest = inputs(1)
        m = args[0].m
        original = m.successors
        m.successors = lambda s, z: np.repeat(original(s, z)[:, 1::2], 2, axis=1)
        with self.assertRaises(ValueError):
            run(args, forest)

    def test_inherited_quantity_reversal_and_terminal_inventory_must_match(self):
        for pos, layer, col in ((7, 0, 14), (9, 0, 25), (7, 1, 27), (5, 3, 27), (9, 2, 18)):
            args, forest = inputs(2)
            args[pos][layer][-1, col] += .02
            with self.subTest(position=pos, layer=layer, col=col), self.assertRaises(ValueError):
                run(args, forest)

    def test_terminal_urgency_charge_is_audited_without_an_outgoing_transition(self):
        args, forest = inputs(1)
        original = args[0].allocation
        def corrupt(s, v):
            z = original(s, v)
            if len(s) >= 4096:
                z['U'] += .01
            return z
        args[0].allocation = corrupt
        with self.assertRaises(ValueError):
            run(args, forest)
