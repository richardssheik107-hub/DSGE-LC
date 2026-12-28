"""Synthetic adjacent months, signed options and deliberate restart errors."""
from itertools import product
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_sequence_rows as rows
from tests.test_lc_dispatch_contingent_rows import example


def sample(j, axis):
    problem, x, v = example(j, axis if axis is not None else 0)
    t = problem.inner
    t.m.mix = np.array([.3, .2, .5])
    if axis is None:
        v[j-1] = v[j-1][:, :32].copy()
        x[j][:, 17] = np.repeat(v[j-1][:, 24], 8)
        problem = None
    owner = problem if problem is not None else t
    allocate = owner.allocation

    def lines(s, u):
        z = allocate(s, u)
        shift = .002*np.arange(len(s)) % .04
        z['q_sc'] += shift
        z['q_mica'] -= shift
        for k, part in zip(rows.ROUTES, t.m.mix, strict=True):
            z['toll_'+k] = z['toll']*part
        return z

    owner.allocation = lines
    return t, x, v, j, problem


class SequenceRows(TestCase):
    def test_two_dynamic_dates_native_address_order_and_menu_midpoint(self):
        for j, axis in product((1, 2), (None, 0, 1)):
            args = sample(j, axis)
            t, x, v, _, problem = args
            owner = t if problem is None else problem
            result = rows.extract(*args)
            self.assertEqual(tuple(result), rows.FIELDS)
            self.assertTrue(all(a.shape == (8**(j+1), 2) for a in result.values()))
            for col in (0, 1):
                i = j+col
                old = owner.allocation(x[i-1], v[i-1])
                z = owner.allocation(x[i], v[i])
                a = np.arange(8**(j+1))//(8 if col == 0 else 1)
                p = a//8
                for name, k in zip(('spot', 'output', 'stock', 'sc', 'mica', 'salt'),
                                   ('spot', 'q', 'plant_stock', 'q_sc', 'q_mica', 'q_salt'), strict=True):
                    np.testing.assert_allclose(result[name][:, col], np.log(z[k][a]/old[k][p]))
                np.testing.assert_allclose(result['basis'][:, col], np.log(z['forward'][a]/z['spot'][a]))
                np.testing.assert_array_equal(result['plan'][:, col], old['planned'][p])
                for name, k in (('q', 'q'), ('physical', 'plant_stock'), ('free', 'inv'),
                                ('toll', 'toll'), ('orders', 'c'), ('unassigned', 'unassigned'),
                                ('toll_sc', 'toll_sc'), ('gate', 'gate_out'), ('picked', 'picked'), ('flex', 'ds')):
                    np.testing.assert_array_equal(result[name][:, col], z[k][a])
                np.testing.assert_allclose(result['own_sc'][:, col], (z['q_sc']-z['toll_sc'])[a])
            if problem is not None:
                self.assertTrue(np.all(result['plan'][:, 0] != np.repeat(x[j][:, 17], 8)))
            np.testing.assert_array_equal(result['plan'][:, 1], x[j+1][:, 17])
            for field in ('q', 'physical', 'free', 'toll_sc', 'own_sc'):
                np.testing.assert_array_equal(result[field][:, 0], result['prev_'+field][:, 1])
            np.testing.assert_allclose(result['gate'], result['picked']+result['flex'])
            np.testing.assert_allclose(result['q']+t.m.loss*result['prev_physical'],
                                       result['physical']+result['gate'])

    def test_signed_selection_handoff_and_outgoing_edge(self):
        for layer, col in ((2, 17), (3, 0), (3, 5), (3, 12), (3, 17), (3, 18), (4, 4)):
            args = sample(2, 1)
            args[1][layer][-1, col] += .01
            with self.subTest(layer=layer, col=col), self.assertRaises(ValueError):
                rows.extract(*args)

    def test_no_sibling_cancellation_or_silent_substitution(self):
        for key in ('toll_sc', 'q_mica', 'held', 'picked', 'ds', 'gate_out', 'unassigned'):
            args = sample(1, None)
            owner = args[0]
            original = owner.allocation
            def corrupt(s, u):
                z = original(s, u)
                if len(s) == 64:
                    z[key] = z[key].copy()
                    z[key][:2] += [.004, -.004]
                return z
            owner.allocation = corrupt
            with self.subTest(key=key), self.assertRaises(ValueError):
                rows.extract(*args)
        with self.assertRaises(ValueError):
            rows.extract(*sample(2, 0)[:4])
