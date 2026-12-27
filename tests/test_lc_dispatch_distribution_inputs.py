from contextlib import contextmanager
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_distribution_inputs as distribution


class DistributionInputsTests(unittest.TestCase):
    def setUp(self):
        signs = np.array(list(product((-1., 1.), repeat=4)))
        self.t = SimpleNamespace(m=SimpleNamespace(eps=signs, title_excluded=0.), arm=None)
        self.t.allocation = self.allocation
        self.days = tuple(distribution.market.DATES)
        self.patches = (patch.object(distribution.market.model, 'installed', side_effect=self.install),
                        patch.object(distribution.path, 'extract', side_effect=self.conditioned))
        self.install_mock, self.extract_mock = [p.start() for p in self.patches]
        for p in self.patches:
            self.addCleanup(p.stop)

    @contextmanager
    def install(self, t, arm):
        self.assertIsNone(t.arm)
        t.arm = arm
        try:
            yield
        finally:
            t.arm = None

    def allocation(self, x, v):
        self.assertIn(self.t.arm, distribution.ARMS)
        spot, q, stock, forward = v.T
        return dict(spot=spot, q=q, plant_stock=stock, forward=forward, held=0., client=0.)

    def conditioned(self, t, k, j, x, v):
        self.assertEqual((t.arm, k, j), x[:3])
        rows = x[3].reshape(-1, 8, 4)
        return np.stack((rows[:, :4].mean((0, 1)), rows[:, 4:].mean((0, 1)))), np.zeros((2, 2))

    def tree(self, arm, i, k, j):
        position = np.arange(8**j)
        step = .001 * ((2 if arm == 'both' else 1) + i + k)
        changes = position[:, None] * np.array([.001, -.002, .003, -.004]) + step
        prior = np.broadcast_to([1., 2., 3., 4.], (8**(j - 1), 4))
        child = np.repeat(prior, 8, axis=0).copy()
        child[:, :3] += changes[:, :3]
        child[:, 3] = child[:, 0] + changes[:, 3]
        v = (None,) * (j - 1) + (np.exp(prior), np.exp(child))
        return (arm, k, j, changes), v

    def stream(self):
        for i, day in enumerate(self.days):
            j = distribution.market.market.opening(day)[1] - 1
            for k in range(8):
                yield day, k, j, self.t, *(self.tree(a, i, k, j) for a in distribution.ARMS)

    def test_reads_once_and_preserves_each_branch_at_native_depth(self):
        with patch.object(distribution.inputs, 'generate', return_value=self.stream()) as generate:
            result = distribution.recover('base', 'root', 'i1_near')
        generate.assert_called_once_with('base', 'root', 'i1_near')
        self.assertEqual(self.extract_mock.call_count, 352)
        self.assertEqual(self.install_mock.call_count, 352)
        self.assertIsNone(self.t.arm)
        self.assertEqual(set(result), {'identity', 'both'})
        for arm, rows in result.items():
            self.assertEqual(len(rows), 22)
            self.assertEqual(sorted(x.shape for x in rows), [(64, 4)] * 21 + [(512, 4)])
            for i, (d, block) in enumerate(zip(self.days, rows, strict=True)):
                j = distribution.market.market.opening(d)[1] - 1
                expected = np.concatenate([self.tree(arm, i, k, j)[0][3] for k in range(8)])
                np.testing.assert_allclose(block, expected, atol=1.e-13, rtol=0.)

    def test_rejects_misordered_or_missing_pairs(self):
        for values, error in ((list(self.stream())[:1], 'Missing'),
                              (list(self.stream())[1:2], 'Ordered')):
            with self.subTest(error=error):
                with (patch.object(distribution.inputs, 'generate', return_value=(x for x in values)),
                      self.assertRaisesRegex(ValueError, error)):
                    distribution.recover('base', 'root', 'i1_near')
                self.assertIsNone(self.t.arm)

    def test_rejects_swapped_target_sign_means_even_if_grand_mean_matches(self):
        def swapped(*args):
            values, endpoints = self.conditioned(*args)
            return values[::-1], endpoints

        self.extract_mock.side_effect = swapped
        with (patch.object(distribution.inputs, 'generate', return_value=self.stream()),
              self.assertRaisesRegex(AssertionError, 'Target sign means')):
            distribution.recover('base', 'root', 'i1_near')
        self.assertIsNone(self.t.arm)
