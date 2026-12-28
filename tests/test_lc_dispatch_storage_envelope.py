"""Synthetic checks for the #687 storage comparison certificate."""
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_storage_envelope as envelope


def case(n=2, depth=4, *, a=.99, b=.35, beta=.8, urgency=.2):
    p = SimpleNamespace(inventory_survival=a, storage_quadratic=b, beta=beta, gamma=(1., 1.))
    m = SimpleNamespace(p=p, share=.5, u=urgency, factor=1.,
                        c0=SimpleNamespace(spot=1., q=1.), qref=.8, pref=1.2,
                        prob=np.full(16, 1./16))
    levels = []
    for j in range(depth):
        size = n*8**j
        constant = lambda x: np.full(size, x)
        c = 1.+.1*(np.arange(size) % 7)
        levels.append(dict(spot=constant(10.), q=constant(3.), producer=c,
                           inv=constant(.5), prior=constant(.5), U=constant(.0),
                           client=constant(.1), earmarked=constant(.1),
                           batch_new=constant(.3), ds=constant(2.)))
    return m, levels


def dense(m, levels):
    """Eliminate a dense stock Jacobian at each independent root."""
    layers = len(levels)-1
    n = len(levels[0]['producer'])
    count = sum(8**j for j in range(layers))
    all_pivots, all_margins, all_errors = [], [], []
    for root in range(n):
        matrix = np.zeros((count, count))
        weights = np.zeros(count)
        for node in range(count):
            j = next(k for k in range(layers) if node < sum(8**i for i in range(k+1)))
            first = sum(8**i for i in range(j))
            idx = root*8**j+node-first
            c = levels[j]['producer'][idx]
            future = levels[j+1]['producer'][8*idx:8*(idx+1)]
            w = np.array([m.p.beta*(c/s)**m.p.gamma[1]/8 for s in future])
            matrix[node, node] = 1.+m.p.storage_quadratic+sum(w)
            for k, weight in enumerate(w):
                child = 8*node+1+k
                if child < count:
                    matrix[node, child] = -weight
                    matrix[child, node] = -1.
                    weights[child] = weight
        d = np.empty(count)
        error = np.zeros(count)
        for i in range(count-1, -1, -1):
            d[i] = matrix[i, i]
            if i:
                parent = (i-1)//8
                matrix[parent, parent] -= weights[i]/d[i]
            if 8*i+1 < count:
                children = range(8*i+1, 8*i+9)
                error[i] = max(sum(weights[c]*(2.e-8+error[c])/d[c] if selected
                                   else weights[c]*1.6e-8
                                   for c, selected in zip(children, subset, strict=True))
                               for subset in product((False, True), repeat=8))
        all_pivots.append(float(d.min()))
        all_margins.append(float(np.min(m.p.inventory_survival-1./d[1:])))
        all_errors.append(error[0])
    return np.array(all_errors), min(all_margins), min(all_pivots)


class StorageEnvelopeTests(unittest.TestCase):
    def test_dense_pivots_and_exhaustive_frontiers(self):
        for depth in (3, 4):
            with self.subTest(depth=depth):
                m, levels = case(depth=depth)
                expected, gap, smallest = dense(m, levels)
                error, margin, pivot = envelope.bounds(m, levels)
                self.assertEqual(error.shape, (2,))
                self.assertNotEqual(error[0], error[1])
                np.testing.assert_allclose(error, expected, rtol=4.e-14, atol=0.)
                self.assertAlmostEqual(margin, gap, places=13)
                self.assertAlmostEqual(pivot, smallest, places=13)
                self.assertTrue((error + 1.e-22 >= expected).all())
                self.assertIs(type(margin), float)
                self.assertIs(type(pivot), float)

    def test_one_edge_price_counterexample_is_rejected(self):
        m, levels = case(n=1, depth=3, b=.001, urgency=0.)
        for j, c in enumerate((1., 1., 800.)):
            levels[j]['producer'].fill(c)
        d = 1.002
        self.assertLess(m.p.inventory_survival-1./d, 0.)
        with self.assertRaisesRegex(ValueError, 'wrong sign'):
            envelope.bounds(m, levels)

    def test_exact_zero_margin_and_fixed_terminal(self):
        m, levels = case(n=1, depth=3, a=.5, b=.5, beta=.5)
        for row in levels:
            row['producer'].fill(1.)
        error, margin, pivot = envelope.bounds(m, levels)
        self.assertEqual(margin, 0.)
        self.assertAlmostEqual(pivot, 1.75)
        # The child pivot is 2. Only its row or the stock frontier can enter.
        np.testing.assert_allclose(error, [8.e-9], atol=1.e-22, rtol=0.)
        levels[-1]['spot'] *= 1.75
        np.testing.assert_array_equal(envelope.bounds(m, levels)[0], error)

    def test_invalid_coefficients_and_levels(self):
        m, levels = case(n=1, depth=3)
        for key, value in (('storage_quadratic', 0.), ('beta', np.inf)):
            changed = SimpleNamespace(**vars(m))
            changed.p = SimpleNamespace(**dict(vars(m.p), **{key: value}))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'finite adjustment'):
                envelope.bounds(changed, levels)
        changed = SimpleNamespace(**dict(vars(m), u=9.))
        with self.assertRaisesRegex(ValueError, 'neighbour monotonicity'):
            envelope.bounds(changed, levels)
        changed = SimpleNamespace(**dict(vars(m), prob=np.arange(16)/120.))
        with self.assertRaisesRegex(ValueError, 'equally weighted'):
            envelope.bounds(changed, levels)
        for column in ('producer', 'prior'):
            altered = [dict(row) for row in levels]
            altered[1][column] = altered[1][column].copy()
            altered[1][column][0] = 0.
            with self.subTest(column=column), self.assertRaises(ValueError):
                envelope.bounds(m, altered)


if __name__ == '__main__':
    unittest.main()
