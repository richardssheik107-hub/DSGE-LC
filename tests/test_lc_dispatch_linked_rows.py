"""Synthetic linked appointments with a bond state affected by the one-time bill."""
from contextlib import nullcontext
from itertools import product
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_linked_rows as linked
from tests.test_lc_dispatch_booking_rows import fixture


def sample(j, fixed=False):
    t, x, v = fixture(j)
    m = t.m
    m.eps = linked.sequence.contingent.SIGNS.copy()
    m.mix = np.array([.3, .2, .5])
    original = t.allocation

    def allocate(s, u):
        z = original(s, u)
        z['consumption'] = np.ones((len(s), 4))
        for k, share in zip(linked.sequence.ROUTES, m.mix, strict=True):
            z['toll_'+k] = share*z['toll']
        return z

    t.allocation = allocate
    if fixed:
        v[j-1][:, 32] = m.c0.flexible/m.qref
        x[j][:, 27] = m.c0.flexible
        with linked.booking.cost.installed(t, x[j][:, 27]):
            s = x[j][:, :27]
            x[j+1] = m.successors(s, t.allocation(s, v[j]))[:, 1::2].reshape(-1, 27)
    return t, x, v, j


class LinkedRows(TestCase):
    def test_order_units_and_one_time_charge(self):
        for j, fixed in product((1, 2), (True, False)):
            t, x, v, _ = sample(j, fixed)
            original = t.allocation
            result = linked.extract(t, x, v, j)
            self.assertIs(original, t.allocation)
            self.assertEqual(tuple(result), linked.sequence.FIELDS)
            self.assertTrue(all(a.shape == (8**(j+1), 2) for a in result.values()))
            prev = original(x[j-1], v[j-1][:, :32])
            for col, i in enumerate((j, j+1)):
                with linked.booking.cost.installed(t, x[j][:, 27]) if i == j else nullcontext():
                    z = t.allocation(x[i][:, :27], v[i])
                child = np.arange(8**(j+1))//(8 if col == 0 else 1)
                parent = child//8
                for field, k in (('spot', 'spot'), ('output', 'q'), ('stock', 'plant_stock'),
                                 ('sc', 'q_sc'), ('mica', 'q_mica'), ('salt', 'q_salt')):
                    np.testing.assert_allclose(result[field][:, col], np.log(z[k][child]/prev[k][parent]))
                np.testing.assert_allclose(result['basis'][:, col], np.log(z['forward'][child]/z['spot'][child]))
                for field, k in (('q', 'q'), ('picked', 'picked'), ('orders', 'c'), ('flex', 'ds'),
                                 ('physical', 'plant_stock'), ('gate', 'gate_out'), ('free', 'inv')):
                    np.testing.assert_array_equal(result[field][:, col], z[k][child])
                np.testing.assert_array_equal(result['plan'][:, col], prev['planned'][parent])
                prev = z
            for k in ('physical', 'free', 'q', 'toll_sc', 'own_sc'):
                np.testing.assert_array_equal(result[k][:, 0], result['prev_'+k][:, 1])
            self.assertGreater(np.max(abs(x[j+1][:, 13])), 0.)
            np.testing.assert_array_equal(x[j+2][:, 13], 0.)

    def test_rejects_restarts_and_bad_appointment_or_terminal_transition(self):
        for j, layer, key in ((1, 1, 27), (1, 2, 13), (1, 3, 17), (1, 4, 12),
                              (2, 1, 6), (2, 3, 0), (2, 3, 18), (2, 4, 13)):
            t, x, v, _ = sample(j)
            x[layer][-1, key] += .001
            with self.subTest(j=j, layer=layer, key=key), self.assertRaises(ValueError):
                linked.extract(t, x, v, j)

    def test_rejects_wrong_target_even_if_averages_match(self):
        args = sample(2)
        baseline = linked.booking.extract(*args)
        for k in ('spot', 'basis', 'sc', 'forecast', 'picked', 'plan', 'flex_price'):
            changed = dict(baseline)
            changed[k] = baseline[k].copy()
            changed[k][:2] += [.01, -.01]
            with self.subTest(k=k), patch.object(linked.booking, 'extract', return_value=changed):
                with self.assertRaises(ValueError):
                    linked.extract(*args)
