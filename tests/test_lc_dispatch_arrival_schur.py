"""Affine synthetic system for all five #815 width combinations."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_arrival_schur as schur, live_tree


class Leaf:
    ns, nu = 27, 32

    def __init__(self):
        self.nodes = 0

    def block(self, x, v, child):
        if child is not None or x.shape[1] != 27 or v.shape[1] != 32:
            raise AssertionError('Only the original terminal block may be reused')
        self.nodes += len(x)
        return live_tree.Tree.block(self, x, v, child)

    def residual(self, x, v):
        r = v.copy()
        r[:, 0] -= .3*x[:, 0] + .2*x[:, 26]
        return r


class Affine:
    branch = np.arange(8)

    def __init__(self):
        self.inner = Leaf()

    def allocation(self, x, v):
        z = {'v': v, 'flow': v[:, 0] + .2*x[:, 0]}
        if x.shape[1] == 28:
            z['flow'] += .3*x[:, 27]
        if v.shape[1] == 33:
            z['extra'] = v[:, 32] + .4*z['flow']
        return z

    def move(self, x, z):
        y = np.zeros((len(x), 8, 27 + int('extra' in z)), dtype=x.dtype)
        y[:, :, 0] = .5*x[:, :1] + .27*z['flow'][:, None] + .1*self.branch
        y[:, :, 26] = .05*self.branch*z['flow'][:, None]
        if 'extra' in z:
            y[:, :, 27] = (.5 + .02*self.branch)*z['extra'][:, None]
        return y

    def equations(self, x, z, children, scaled):
        if not scaled:
            raise AssertionError('Expected the scaled residuals')
        future = children['flow'].reshape(-1, 8) @ ((1 + self.branch)/36)
        r = z['v'].copy()
        r[:, 0] += .21*future - .4*x[:, 0]
        if x.shape[1] == 28:
            r[:, 0] += .31*x[:, 27]
        if 'extra' in z:
            r[:, 32] += .29*future - .18*z['flow'] - .35
        if 'extra' in children:
            r[:, 0] += .13*children['extra'].reshape(-1, 8).mean(axis=1)
        return r

    def states(self, v):
        x = [np.full((1, 27), .75)]
        for u in v[:-1]:
            y = self.move(x[-1], self.allocation(x[-1], u))
            x.append(y.reshape(-1, y.shape[-1]))
        return x

    def residuals(self, x, v):
        z = [self.allocation(a, b) for a, b in zip(x, v, strict=True)]
        return [self.equations(x[i], z[i], z[i+1], True) for i in range(4)] + [
            self.inner.residual(x[4], v[4])]


class ArrivalSchur(unittest.TestCase):
    def setUp(self):
        self.p = Affine()
        rng = np.random.default_rng(815)
        self.v = [rng.normal(size=(8**i, width))
                  for i, width in enumerate((33, 33, 33, 32, 32))]
        self.x = self.p.states(self.v)

    def test_scaled_rows_and_full_feedback(self):
        p, x, v = self.p, self.x, self.v
        snapshot = [a.copy() for a in x+v]
        before = p.residuals(x, v)
        update = schur.eliminate(p, x, v)
        self.assertEqual(p.inner.nodes, 4096)
        np.testing.assert_array_equal(update[0][1], 0.)
        for i in (1, 2, 3):
            self.assertGreater(np.max(abs(update[i][1][:, 0, 27])), .1)
        for alpha in (0., .375, 1.):
            xx, vv = schur.trial(p, x, v, update, alpha)
            for a, b in zip(xx, p.states(vv), strict=True):
                np.testing.assert_array_equal(a, b)
            for old, new in zip(before, p.residuals(xx, vv), strict=True):
                np.testing.assert_allclose(new, (1-alpha)*old, atol=2e-13, rtol=0.)
        for a, b in zip(snapshot, x+v, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_incomplete_middle_state_control_and_feedback(self):
        p, x, v = self.p, self.x, self.v
        with self.assertRaisesRegex(ValueError, 'layer 2'):
            schur.eliminate(p, x, v[:2]+[v[2][:, :32]]+v[3:])
        with self.assertRaisesRegex(ValueError, 'layer 3'):
            schur.eliminate(p, x[:3]+[x[3][:, :27]]+x[4:], v)
        self.assertEqual(p.inner.nodes, 0)
        updates = [(np.zeros_like(u), np.zeros((*u.shape, a.shape[1])))
                   for a, u in zip(x, v, strict=True)]
        with self.assertRaises(ValueError):
            schur.trial(p, x, v, updates, np.nan)
        g, H = updates[1]
        updates[1] = g, H[:, :, :27]
        with self.assertRaisesRegex(ValueError, 'layer 1'):
            schur.trial(p, x, v, updates, 1.)


if __name__ == '__main__':
    unittest.main()
