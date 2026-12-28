from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_storage_block as storage


def urgency(m, row, i, j):
    balance = m.share * (row['q'] - row['client'] - row['earmarked'] - i)
    shortage = balance - (1 - m.share) * m.p.inventory_survival * j
    return m.u * np.maximum(shortage, 0.)


def gradient(m, rows, stocks, j):
    current, next_row = rows[j:j + 2]
    i, after = stocks[j:j + 2]
    before = np.repeat(stocks[j - 1], 8)
    inherited = np.repeat(i, 8)
    a, d = m.p.inventory_survival, m.share
    k = m.factor * m.c0.spot / m.c0.q
    result = np.zeros_like(i)
    now = urgency(m, current, i, before)
    later = urgency(m, next_row, after, inherited)
    for r in range(len(i)):
        pv = 0.
        for child in range(8 * r, 8 * (r + 1)):
            discount = m.p.beta * (current['producer'][r] / next_row['producer'][child])**m.p.gamma[1]
            receipt = a * (next_row['spot'][child] + (1 - d) * later[child]) + k * (after[child] - i[r])
            pv += discount * receipt / 8
        result[r] = (current['spot'][r] + m.p.storage_linear + m.p.storage_quadratic * i[r]
                     + k * (i[r] - before[r]) - d * now[r] - pv)
    return result


def example(depth, u, *, kink=False):
    p = SimpleNamespace(inventory_survival=.99, beta=.91, gamma=[1., 1.8], storage_linear=.03, storage_quadratic=.35)
    m = SimpleNamespace(p=p, share=.7, u=u, factor=1.4, c0=SimpleNamespace(spot=1., q=1.), qref=.8, pref=1.6)
    stocks = [np.array([.7])]
    rows = []
    for j in range(depth):
        n = 8**j
        if j == 1:
            stocks.append(np.array([.03, .05, .12, .28, .55, .62, .73, .8]) if kink else .5 + .01 * np.arange(n))
        elif j > 1:
            stocks.append(.27 + .02 * (np.arange(n) % 8))
        prior = np.repeat(stocks[j - 1], 8) if j else np.full(n, .6)
        q = 2. + .03 * (np.arange(n) % 8)
        if kink and j == depth - 1:
            q = stocks[j] + .1 + .015
        if kink and j == 1:
            q = stocks[j] + .1 + .1 + .04 * np.arange(n)
        row = dict(q=q, spot=np.full(n, 9.), inv=stocks[j], prior=prior, batch_new=np.full(n, .15),
                   client=np.full(n, .05), earmarked=np.full(n, .05), ds=np.full(n, .6),
                   producer=1.2 + .007 * (np.arange(n) % 8))
        row['U'] = urgency(m, row, row['inv'], prior)
        rows.append(row)
    for j in reversed(range(1, depth - 1)):
        rows[j]['spot'] -= gradient(m, rows, stocks, j)
    return m, rows, stocks


class StorageBlockTests(unittest.TestCase):
    def test_reproduces_the_signed_path_and_does_not_mutate_it(self):
        m, rows, prior = example(4, .9)
        saved = [{k: v.copy() for k, v in row.items()} for row in rows]
        new, count = storage.solve(m, rows, prior[0])
        self.assertEqual(count, 0)
        for a, b in zip(new, prior, strict=True):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(rows, saved, strict=True):
            for k in a:
                np.testing.assert_array_equal(a[k], b[k])

    def test_coupled_interior_matches_independent_dense_linear_solution(self):
        m, rows, original = example(4, 0.)
        root = np.array([.9])
        old = np.concatenate(original[1:-1])

        def residual(v):
            stocks = [root, v[:8], v[8:], original[-1]]
            return np.concatenate([gradient(m, rows, stocks, j) for j in (1, 2)])

        r = residual(old)
        jac = np.column_stack([residual(old + e) - r for e in np.eye(len(old))])
        expected = old - np.linalg.solve(jac, r)
        self.assertGreater(expected.min(), 0.)
        new, count = storage.solve(m, rows, root)
        self.assertEqual(count, 1)
        np.testing.assert_allclose(np.concatenate(new[1:-1]), expected, atol=1.e-12, rtol=0.)
        np.testing.assert_array_equal(new[0], root)
        np.testing.assert_array_equal(new[-1], original[-1])

    def test_rush_switches_at_a_fixed_leaf_and_dynamic_stock_can_hit_zero(self):
        m, rows, original = example(3, 2., kink=True)
        new, count = storage.solve(m, rows, np.zeros(1))
        self.assertGreater(count, 0)
        self.assertTrue((new[1] == 0.).any())
        self.assertTrue((new[1] > 0.).any())
        g = gradient(m, rows, new, 1)
        self.assertGreaterEqual(g.min(), -storage.RAW)
        np.testing.assert_allclose(new[1] * g, 0., atol=storage.INTERNAL, rtol=0.)
        np.testing.assert_array_equal(new[-1], original[-1])
        renewed = urgency(m, rows[-1], new[-1], np.repeat(new[1], 8))
        self.assertTrue(((renewed > 0.) != (rows[-1]['U'] > 0.)).any())

    def test_checks_lineage_urgency_and_failure_after_iteration_limit(self):
        m, rows, original = example(3, .9)
        with self.assertRaises(ValueError):
            storage.solve(m, rows, [-.1])
        for field in ('prior', 'U'):
            altered = [dict(r) for r in rows]
            altered[-1][field] = altered[-1][field] + .01
            with self.subTest(field=field), self.assertRaises(ValueError):
                storage.solve(m, altered, original[0])
        with patch.object(storage, 'MAX_STEPS', 0), self.assertRaisesRegex(ValueError, 'inventory KKT failed'):
            storage.solve(m, rows, [.1])
