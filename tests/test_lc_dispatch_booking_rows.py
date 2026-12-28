import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_booking_rows as rows, dispatch_contingent_rows as contingent
from tests.test_lc_dispatch_dated_market import fixture as original
from tests.test_lc_dispatch_defer_compare import allocate, successors


def fixture(j):
    t, X, V = original(j)
    m = t.m
    t.clock, t.nu, m.ns, m.nu = m, 32, 27, 26
    m.recover = m.conditions = None
    m.p = SimpleNamespace(storage_linear=.02, alpha_s=.45, alpha_c=.15, labor_share=.4,
                          epsilon=2., beta=.97)

    def plain(x, v):
        z = allocate(x, v)
        units = np.ones(len(x))
        z.update({key: units.copy() for key in ('w', 'nd', 'nw', 'n0', 'yb', 'pb', 'output', 'y0',
                                                'bond_price', 'queue_shadow', 'raw_bond_sum')})
        z['next_bonds'] = np.zeros((len(x), 4))
        extra = np.maximum(z['ds'] - m.c0.flexible, 0.)
        z['flex_price'] = z['spot'] + m.flex_k * extra
        z['dispatch_bill'] = m.p.storage_linear*z['held'] + .5*m.flex_k*extra**2
        return z

    def advance(x, z):
        y = successors(x, z)
        y[:, :, 13] = z['next_bonds'][:, 2, None]
        return y

    t.allocation, m.successors = plain, advance
    parent_h = 2.65 + .01*np.arange(8**(j - 1))
    V[j - 1] = np.column_stack((V[j - 1], parent_h/m.qref))
    h = np.repeat(parent_h, 8)
    for i in range(4):
        x = X[i][:, :27]
        with rows.cost.installed(t, h) if i == j else nullcontext():
            z = t.allocation(x, V[i][:, :32])
            new = m.successors(x, z)[:, 1::2].reshape(-1, 27)
        X[i + 1] = np.column_stack((new, h)) if i + 1 == j else new
    return t, X, V


class BookingRowsTests(unittest.TestCase):
    def test_market_and_native_amounts_at_both_target_layers(self):
        for j in (1, 2):
            t, X, V = fixture(j)
            with patch.object(rows.cost, 'installed', wraps=rows.cost.installed) as install:
                data = rows.extract(t, X, V, j)
            self.assertEqual(install.call_count, 1)
            np.testing.assert_array_equal(install.call_args.args[1], X[j][:, 27])
            self.assertEqual(tuple(data), rows.FIELDS)
            self.assertEqual(rows.FIELDS[:len(contingent.FIELDS)], contingent.FIELDS)
            self.assertTrue(all(z.shape == (8**j,) for z in data.values()))
            before = t.allocation(X[j - 1], V[j - 1][:, :32])
            here = t.allocation(X[j][:, :27], V[j])
            for key, source in zip(contingent.MARKET[:3], ('spot', 'q', 'plant_stock'), strict=True):
                np.testing.assert_allclose(data[key], np.log(here[source] / np.repeat(before[source], 8)))
            np.testing.assert_allclose(data['basis'], np.log(here['forward'] / here['spot']))
            np.testing.assert_array_equal(data['selected'], data['plan'])
            np.testing.assert_array_equal(data['menu'], 0.)
            np.testing.assert_array_equal(data['forecast'], here['planned'])
            np.testing.assert_array_equal(data['booked'], np.repeat(V[j - 1][:, 32] * t.m.qref, 8))
            np.testing.assert_array_equal(data['ds'], data['flex'])
            gap = data['ds'] - data['booked']
            self.assertLess(gap.min(), 0.)
            self.assertGreater(gap.max(), 0.)
            np.testing.assert_array_equal(data['booking_gap'], gap)
            np.testing.assert_allclose(data['booking_cost'], .5*t.m.u*gap**2)
            np.testing.assert_allclose(data['flex_price'], here['flex_price'] + t.m.u*gap)
            np.testing.assert_allclose(data['gate'], data['picked'] + data['flex'])
            np.testing.assert_allclose(data['physical'] + data['gate'],
                                       data['q'] + t.m.loss*data['prev_physical'])
            data['booked'][0] = 0.
            self.assertGreater(X[j][0, 27], 0.)

    def test_rejects_mismatched_bookings_and_expired_state(self):
        for layer, column in ((1, 27), (2, 13)):
            t, X, V = fixture(1)
            X[layer][0, column] += .01
            with self.subTest(layer=layer), self.assertRaisesRegex(ValueError, 'transition accounts'):
                rows.extract(t, X, V, 1)

    def test_checks_receiving_cost_even_if_successor_state_is_unchanged(self):
        t, X, V = fixture(2)
        original_cost = rows.cost._adapt

        def bad_price(m, z, h):
            z = original_cost(m, z, h)
            z['booking_cost'][:2] += [.001, .001]
            return z

        with patch.object(rows.cost, '_adapt', side_effect=bad_price):
            with self.assertRaisesRegex(ValueError, 'transition accounts'):
                rows.extract(t, X, V, 2)


if __name__ == '__main__':
    unittest.main()
