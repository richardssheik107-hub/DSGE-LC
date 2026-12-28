"""Synthetic signed production menus with nonconstant producer discounts."""
from itertools import product
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_contingent_rows as rows
from tests.test_lc_dispatch_defer_compare import allocate, sample


def allocation(s, v):
    z = allocate(s, v[:, :32])
    z['planned'] = v[:, 24]
    z['consumption'] = np.column_stack((z['spot'], 2.+z['q'], z['c'], z['q']))
    return z


def forecast(z, use):
    q = z['q'].reshape(-1, 8)[:, use]
    return np.average(q, axis=1, weights=(2.+q)**-2)


def example(j, axis, scale=2.):
    p, X, V, *_ = sample(j, False)
    m = p.m
    p.j, p.axis, p.arm = j, axis, ('demand', 'material')[axis]
    p.start = X[0].copy()
    m.qref = scale
    m.p = SimpleNamespace(beta=.97, gamma=(1., 2., 3., 1.))
    m.prob = np.full(16, 1./16)
    m.eps = np.array(list(product((-1., 1.), repeat=4)))
    signs = m.eps[1::2, axis]
    p.inner.allocation = allocation

    def menu(s, v):
        z = allocation(s, v)
        if v.shape[1] == 33:
            z['menu'] = v[:, 32]*m.qref
        return z
    p.allocation = menu
    for u in V:
        u[:, 24] = 1.1*u[:, 0]
    V[j-1] = np.column_stack((V[j-1], np.zeros(8**(j-1))))
    # The positive group commits to lower production. Menu is signed.
    V[j][:, 1] -= np.tile(signs, 8**(j-1))*.65
    V[j][:, 3] += np.arange(len(V[j]))*.01
    z = allocation(X[j], V[j])
    minus, plus = [forecast(z, use) for use in (signs < 0., signs > 0.)]
    V[j-1][:, 24] = (minus+plus)/2.
    V[j-1][:, 32] = (plus-minus)/(2.*scale)
    X[j][:, 17] = np.where(signs > 0., plus[:, None], minus[:, None]).ravel()
    X[j+1] = m.successors(X[j], z)[:, 1::2].reshape(-1, 27)
    V[j][:, 24] = forecast(allocation(X[j+1], V[j+1]), slice(None))
    for i in range(j, 4):
        X[i+1] = m.successors(X[i], allocation(X[i], V[i]))[:, 1::2].reshape(-1, 27)
    return p, X, V


class ContingentRows(TestCase):
    def test_both_groupings_and_native_parent_order(self):
        for j, axis in product((1, 2), (0, 1)):
            p, x, v = example(j, axis)
            row = rows.extract(p, x, v)
            self.assertEqual(tuple(row), rows.FIELDS)
            self.assertTrue(all(y.shape == (8**j,) for y in row.values()))
            z = p.allocation(x[j], v[j])
            parent = p.allocation(x[j-1], v[j-1])
            def prev(k):
                return np.repeat(parent[k], 8)
            expected = (np.log(z['spot']/prev('spot')), np.log(z['q']/prev('q')),
                        np.log(z['plant_stock']/prev('plant_stock')), np.log(z['forward']/z['spot']),
                        prev('q'), prev('planned'), prev('menu'), x[j][:, 17], z['q'],
                        z['q_sc'], z['q_mica'], z['q_salt'], z['gate_out'], z['picked'],
                        z['ds'], z['plant_stock'], prev('plant_stock'), z['inv'], z['c'],
                        prev('c'), z['planned'], z['batch_new'], z['unassigned'])
            for k, value in zip(rows.FIELDS, expected, strict=True):
                np.testing.assert_allclose(row[k], value, rtol=0., atol=1.e-13)
            self.assertTrue((row['menu'] < 0.).all())
            signs = np.tile(p.m.eps[1::2, axis], 8**(j-1))
            np.testing.assert_allclose(row['selected'], row['plan']+row['menu']*signs)

    def test_pooled_zero_does_not_excuse_conditional_errors(self):
        p, x, v = example(1, 0)
        q = p.allocation(x[1], v[1])['q']
        pooled = np.average(q, weights=(2.+q)**-2)
        v[0][:, 24] = x[1][:, 17] = pooled
        v[0][:, 32] = 0.
        self.assertAlmostEqual(np.mean((pooled-q)/(2.+q)**2), 0.)
        with self.assertRaisesRegex(ValueError, 'conditional schedule FOC'):
            rows.extract(p, x, v)

    def test_scaled_and_raw_forecast_gates(self):
        for scale, gap in ((.1, 5.e-9), (10., 4.e-8)):
            p, x, v = example(1, 1, scale)
            v[0][:, 24] += gap
            x[1][:, 17] += gap
            with self.subTest(scale=scale), self.assertRaisesRegex(ValueError, 'conditional schedule FOC'):
                rows.extract(p, x, v)

    def test_wrong_sign_swapped_state_and_spurious_child_menu_fail(self):
        for layer, k in ((1, 17), (2, 17), (2, 18), (2, 12), (3, 5)):
            p, x, v = example(2, 1)
            x[layer][-1, k] += .1
            with self.subTest(layer=layer, k=k), self.assertRaises(ValueError):
                rows.extract(p, x, v)
        p, x, v = example(2, 1)
        v[2] = np.column_stack((v[2], np.zeros(len(v[2]))))
        with self.assertRaises(ValueError):
            rows.extract(p, x, v)

    def test_bad_physical_and_collateral_twin_cannot_hide_in_averages(self):
        for k in ('gate_out', 'q_sc', 'plant_stock', 'spot'):
            p, x, v = example(1, 0)
            original = p.allocation
            def corrupt(s, u):
                z = original(s, u)
                if len(s) == 16:
                    z[k][[0, 2]] += [.01, -.01]
                return z
            p.allocation = corrupt
            with self.subTest(k=k), self.assertRaises(ValueError):
                rows.extract(p, x, v)
