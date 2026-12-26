"""Synthetic independent affine checks on the #597 correction."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scripts.lc_evidence import delivery_worker_corrector as m


class Affine(m.live_tree.Tree):
    ns, nu = 27, 32

    def __init__(self):
        self.center = np.linspace(-.07, .09, self.ns)

    def allocation(self, x, v):
        return dict(policy=v)

    def move(self, x, z):
        u = z['policy']
        y = .2*np.repeat(x[:, None, :], 8, axis=1)
        y[:, :, 0] += .3*u[:,1,None]+np.linspace(-.1, .1, 8)
        y[:, :, 11] += .11*u[:,6,None]
        return y

    def residual(self, x, v, child=None, scaled=True):
        if child is not None:
            return super().residual(x, v, child, scaled)
        row = v.copy()
        row[:, :27] -= .4*x
        row[:, 6] += .2*v[:,10]-.03
        row[:, 10] += .5*x[:,11]
        return row

    def equations(self, x, z, future, scaled):
        row = self.residual(x, z['policy'])
        mean = future['policy'].reshape(len(x), 8, self.nu).mean(1)
        row[:, 6] += .16*mean[:,10]
        row[:, 10] -= .11*mean[:,6]
        return row


def original_rows(t, x, v):
    rows = []
    for j, (s, u) in enumerate(zip(x, v, strict=True)):
        if j == len(v)-1:
            rows.append(t.residual(s, u))
        else:
            z = t.allocation(s, u)
            child = t.allocation(x[j+1], v[j+1])
            rows.append(t.equations(s, z, child, True))
    return rows


class CorrectorTest(unittest.TestCase):
    def setUp(self):
        self.t = Affine()
        rng = np.random.default_rng(597)
        self.v = [rng.normal(0., .05, (8**j, 32)) for j in range(5)]
        self.x = self.t.state(self.v)

    def test_zero_target_is_the_original_direction(self):
        target = [np.zeros_like(v) for v in self.v]
        baseline = self.t.eliminate(self.x, self.v)
        got = m.correction(self.t, self.x, self.v, target)
        for original, candidate in zip(baseline, got, strict=True):
            for a,b in zip(original, candidate, strict=True):
                self.assertEqual(a.tobytes(), b.tobytes())

    def test_target_equals_current_residual(self):
        target = original_rows(self.t, self.x, self.v)
        original = self.t.eliminate(self.x, self.v)
        update = m.correction(self.t, self.x, self.v, target)
        for (g, H), (_, reference) in zip(update, original, strict=True):
            assert_allclose(g, 0., atol=1.e-15, rtol=0.)
            assert_array_equal(H, reference)
        xx, vv = self.t.trial(self.x, self.v, update, 1.)
        for a, b in zip(xx+vv, self.x+self.v, strict=True):
            assert_allclose(a, b, atol=1.e-15, rtol=0.)

    def test_unique_targets_across_layers_chunks_and_columns(self):
        def unexpected_block(*_):
            self.fail('Correction must call the canonical block, not an installed replacement')
        self.t.block = unexpected_block
        originals = self.x+self.v
        old = [a.copy() for a in originals]
        target = []
        for j in range(5):
            i = np.arange(8**j, dtype=float)[:, None]
            cols = np.arange(32, dtype=float)
            target.append((.00001*i-.0003*cols+.04*j)*(-1.)**j)
        old_target = [z.copy() for z in target]
        update = m.correction(self.t, self.x, self.v, target)
        xx, vv = self.t.trial(self.x, self.v, update, 1.)
        got = original_rows(self.t, xx, vv)
        for a, b in zip(target, got, strict=True):
            assert_allclose(a, b, atol=1.e-15, rtol=0.)
        for i in (0, 83, 84, 85, 4095):
            self.assertAlmostEqual(vv[-1][i, 31], target[-1][i, 31])
        for a, b in zip(old+old_target, originals+target, strict=True):
            assert_array_equal(a, b)
        self.assertIs(self.t.block, unexpected_block)

    def test_malformed_targets_are_rejected_before_elimination(self):
        target = [np.zeros_like(v) for v in self.v]
        for bad in (np.zeros((512, 31)), np.full((512, 32), np.inf),
                    np.zeros((512, 32), dtype=complex)):
            with self.subTest(shape=bad.shape, dtype=bad.dtype):
                rows = target.copy()
                rows[3] = bad
                with self.assertRaisesRegex(ValueError, 'Finite real'):
                    m.correction(self.t, self.x, self.v, rows)
        with self.assertRaisesRegex(ValueError, 'four-step'):
            m.correction(self.t, self.x, self.v, target[:-1])
