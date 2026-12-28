import unittest
from contextlib import contextmanager, nullcontext

import numpy as np

from scripts.lc_evidence import dispatch_dated_market as market
from tests.test_lc_dispatch_defer_compare import allocate, sample, successors


def fixture(j):
    problem, x, v, _, _, _ = sample(j)
    t = problem.inner
    t.m.carry = t.m.storage = True
    t.m.u = t.m.flex_k = .2
    t.m.prob = np.full(16, .0625)
    # Vary parent quotes and inherited outcomes as well as child quotes.
    for u in v:
        u[:, 0] += .03 * (np.arange(len(u)) % 8)
        u[:, 3] += .04 * (np.arange(len(u)) % 8)
    for k in range(4):
        x[k + 1] = successors(x[k], allocate(x[k], v[k]))[:, 1::2].reshape(-1, 27)
    return t, x, v


class DatedMarketTests(unittest.TestCase):
    def test_original_columns_and_level_identities_on_both_target_layers(self):
        names = ('spot', 'output', 'stock', 'basis', 'plan', 'prior_basis', 'q', 'prev_q',
                 'toll', 'prev_orders', 'orders', 'physical', 'prev_physical', 'picked', 'flex', 'gate')
        self.assertEqual(market.FIELDS, names)
        for j in (1, 2):
            t, x, v = fixture(j)
            p, z = [allocate(x[k], v[k]) for k in (j - 1, j)]

            def parent(k):
                return np.repeat(p[k], 8)

            rows = market.extract(t, x, v, j, lambda *_: nullcontext())
            result = dict(zip(market.FIELDS, rows.T, strict=True))
            expected = [np.log(z[k] / parent(k)) for k in ('spot', 'q', 'plant_stock')]
            expected += [np.log(z['forward'] / z['spot']), np.log(parent('planned') / parent('q')),
                         np.log(parent('forward') / parent('spot')), z['q'], parent('q'), z['toll'],
                         parent('c'), z['c'], z['plant_stock'], parent('plant_stock'), z['picked'],
                         z['ds'], z['gate_out']]
            self.assertEqual(rows.shape, (8**j, 16))
            np.testing.assert_allclose(rows, np.column_stack(expected))
            np.testing.assert_allclose(result['gate'], result['picked'] + result['flex'])
            np.testing.assert_allclose(result['physical'] + result['gate'],
                                       result['q'] + t.m.loss * result['prev_physical'])

    def test_target_only_cost_is_active_for_allocation_and_successors(self):
        for j in (1, 2):
            t, x, v = fixture(j)
            baseline = market.extract(t, x, v, j)
            charges, entered = [], []
            t.m.adjustment_q = 0.

            @contextmanager
            def install(tree, layer, target):
                self.assertIs(tree, t)
                self.assertEqual(target, j)
                entered.append(layer)
                previous = tree.m.adjustment_q
                tree.m.adjustment_q = .2 if layer == target else 0.
                try:
                    yield
                finally:
                    tree.m.adjustment_q = previous

            def dated_allocate(state, controls):
                updated = controls.copy()
                fee = t.m.adjustment_q
                charges.append(('allocation', fee))
                updated[:, 1] += fee
                updated[:, 3] += fee
                return allocate(state, updated)

            def dated_successors(state, z):
                charges.append(('successors', t.m.adjustment_q))
                child = successors(state, z)
                child[:, :, 12] = t.m.adjustment_q
                return child

            t.allocation, t.m.successors = dated_allocate, dated_successors
            with install(t, j, j):
                z = t.allocation(x[j], v[j])
                x[j + 1] = t.m.successors(x[j], z)[:, 1::2].reshape(-1, 27)
            entered.clear()
            charges.clear()
            rows = market.extract(t, x, v, j, install)
            self.assertEqual(entered, [j - 1, j])
            self.assertEqual(charges, [('allocation', 0.), ('successors', 0.),
                                       ('allocation', .2), ('successors', .2)])
            self.assertEqual(t.m.adjustment_q, 0.)
            np.testing.assert_array_equal(rows[:, 4:6], baseline[:, 4:6])
            np.testing.assert_allclose(rows[:, 0] - baseline[:, 0], .2)
            np.testing.assert_allclose(rows[:, 6] - baseline[:, 6], .2)
            with self.assertRaisesRegex(ValueError, 'transition accounts'):
                market.extract(t, x, v, j)

    def test_rejects_inconsistent_books_and_wrong_both_policy(self):
        for field in ('toll', 'q_sc', 'batch_new', 'held', 'picked', 'gate_out'):
            t, x, v = fixture(1)

            def corrupt(state, controls):
                z = allocate(state, controls)
                if len(state) > 1:
                    z[field][:2] += [.01, -.01]
                return z

            t.allocation = corrupt
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'transition accounts'):
                market.extract(t, x, v, 1)

        t, x, v = fixture(1)
        t.m.carry = False
        with self.assertRaisesRegex(ValueError, 'registered BOTH model'):
            market.extract(t, x, v, 1)


if __name__ == '__main__':
    unittest.main()
