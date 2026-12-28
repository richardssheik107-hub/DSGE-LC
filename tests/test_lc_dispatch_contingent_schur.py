"""Synthetic affine menu trees with an independent closed-form solution."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scripts.lc_evidence import dispatch_contingent_schur as schur


class Ordinary:
    """Exact regular-node response, independent of complex differentiation."""
    def __init__(self):
        self.dynamic = self.leaves = 0

    def block(self, x, v, child):
        if v.shape[1] != 32 or (child is not None and child[0].shape[2] != 32):
            raise AssertionError('A menu must go through the rectangular block')
        if child is None:
            self.leaves += len(x)
        else:
            self.dynamic += len(x)
        H = np.zeros((len(x), 32, 27))
        H[:, 0, 0], H[:, 0, 17] = .2, .25
        H[:, 18, 0], H[:, 18, 17] = .06, .175
        g = -v.copy()
        output = 1.+.2*x[:, 0]+.25*x[:, 17]
        g[:, 0] += output
        g[:, 18] += .3*output+.1*x[:, 17]
        return g, H


class Menu:
    def __init__(self, j, axis):
        self.j = j
        self.inner = Ordinary()
        self.signs = np.array(([-1.]*4+[1.]*4) if axis == 0 else [-1., -1., 1., 1.]*2)

    def allocation(self, x, v):
        return dict(v=v)

    def move(self, x, z):
        v = z['v']
        y = np.zeros((len(x), 8, 27), dtype=x.dtype)
        y[:, :, 0] = self.signs+.25*x[:, 17, None]
        y[:, :, 17] = v[:, 18, None]
        if v.shape[1] == 33:
            y[:, :, 17] += self.signs*v[:, 32, None]
        return y

    def equations(self, x, z, future, scaled):
        v = z['v']
        out = v.copy()
        out[:, 0] -= 1.+.2*x[:, 0]+.25*x[:, 17]
        if future is not None and future['v'].shape[1] == 33:
            # Expose the derivative of an ordinary parent with respect to
            # all eight menu children, including their affine corrections.
            child = future['v'].reshape(-1, 8, 33)
            out[:, 0] -= .15*(child[:, :, 18]+child[:, :, 32]).mean(1)
        if v.shape[1] == 33:
            q = future['v'][:, 0].reshape(-1, 8)
            for row, sign in ((18, -1.), (32, 1.)):
                out[:, row] = v[:, 18]+sign*v[:, 32]-q[:, self.signs == sign].mean(1)
        else:
            out[:, 18] -= .3*v[:, 0]+.1*x[:, 17]
        return out

    def tree(self):
        x, v = [np.zeros((1, 27))], []
        x[0][0, [0, 17]] = [.1, .4]
        for i in range(5):
            r = np.arange(8**i)
            u = np.zeros((len(r), 32+int(i == self.j-1)))
            u[:, 0] = .6+.04*(r % 11)
            u[:, 18] = .7+.02*(r % 5)
            u[:, 31] = .03*(r % 17)
            if i == self.j-1:
                u[:, 32] = -.04*(r % 4)
            v.append(u)
            if i < 4:
                x.append(self.move(x[-1], self.allocation(x[-1], u)).reshape(-1, 27))
        return x, v

    def residual(self, x, v):
        z = [self.allocation(a, b) for a, b in zip(x, v, strict=True)]+[None]
        return [self.equations(x[i], z[i], z[i+1], True) for i in range(5)]


class ContingentSchur(unittest.TestCase):
    def test_group_plans_and_earlier_feedback(self):
        for j in (1, 2):
            for axis in (0, 1):
                with self.subTest(j=j, axis=axis):
                    p = Menu(j, axis)
                    x, v = p.tree()
                    update = schur.eliminate(p, x, v)
                    self.assertEqual(p.inner.leaves, 4096)
                    self.assertEqual(p.inner.dynamic, sum(8**i for i in range(j, 4)))
                    self.assertEqual(update[j-1][1].shape, (8**(j-1), 33, 27))
                    self.assertFalse(update[0][1].any())
                    if j == 2:
                        assert_allclose(update[1][1][:, 18, 17], .05/.75, atol=1.e-14)
                    xx, vv = schur.trial(p, x, v, update, 1.)
                    # N_sign = 1+.25*N_sign+.2*(sign+.25*x17).
                    parent = xx[j-1][:, 17]
                    assert_allclose(vv[j-1][:, 18], (1.+.05*parent)/.75, atol=1.e-14)
                    assert_allclose(vv[j-1][:, 32], .2/.75, atol=1.e-14)
                    planned = (1.+.05*parent[:, None]+.2*p.signs)/.75
                    assert_allclose(xx[j][:, 17], planned.ravel(), atol=1.e-14)
                    root = 1.+.2*.1+.25*.4
                    if j == 2:
                        # Solve the extra parent equation directly.
                        root = (root+.15*(1.2+.05*.1*.4)/.75)/(1.-.15*.05*.3/.75)
                    self.assertAlmostEqual(vv[0][0, 0], root)
                    for err in p.residual(xx, vv):
                        assert_allclose(err, 0., atol=2.e-14)

    def test_damping_every_descendant_and_input_immutability(self):
        p = Menu(2, 1)
        x, v = p.tree()
        before = [a.copy() for a in x+v]
        residual = p.residual(x, v)
        update = schur.eliminate(p, x, v)
        for alpha in (0., .375):
            xx, vv = schur.trial(p, x, v, update, alpha)
            assert_array_equal(xx[0], x[0])
            for i in range(4):
                expected = p.move(xx[i], p.allocation(xx[i], vv[i]))
                assert_array_equal(xx[i+1], expected.reshape(-1, 27))
            for new, old in zip(p.residual(xx, vv), residual, strict=True):
                assert_allclose(new, (1.-alpha)*old, atol=2.e-14, rtol=0.)
        for original, actual in zip(before, x+v, strict=True):
            assert_array_equal(actual, original)

    def test_no_deferral_state_or_extra_delivery_decision(self):
        p = Menu(1, 0)
        x, v = p.tree()
        self.assertEqual(schur._layout(p, x, v), 1)
        for date in (0, 3, True, 1.):
            with self.assertRaises(ValueError):
                schur._layout(Menu(date, 0), x, v)
        for a, b in ((x[:-1], v[:-1]), (x, [v[0][:, :32], *v[1:]]),
                     ([x[0], np.zeros((8, 28)), *x[2:]], v),
                     (x, [v[0], np.zeros((8, 33)), *v[2:]])):
            with self.assertRaises(ValueError):
                schur.eliminate(p, a, b)
        update = [(np.zeros_like(u), np.zeros((*u.shape, 27))) for u in v]
        with self.assertRaises(ValueError):
            schur.trial(p, x, v, update, np.inf)
        update[0] = update[0][0], np.zeros((1, 32, 27))
        with self.assertRaises(ValueError):
            schur.trial(p, x, v, update, .5)
