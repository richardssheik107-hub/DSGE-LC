"""Public synthetic examples for the single retrospective assignment."""
from copy import deepcopy
import unittest
import numpy as np

from scripts.lc_evidence import dispatch_restart_assignment as r
from tests.test_lc_dispatch_restart_joint import fixture


class Assignment(unittest.TestCase):
    def test_cumulative_and_parent_order(self):
        q = np.ones((72, 3))
        q[0] *= 1.05
        q[8] *= 1.10
        q[9:16] *= 1.05
        mask = r.total_mask(q, 3., [.99, 1.06], [.99, 1.06], [.99, 1.08])
        self.assertFalse(mask[0])
        self.assertTrue(mask[1:].all())
        self.assertTrue(r.total_mask(q, 3., [.99, 1.06], [.99, 1.06], [.99, 1.11]).all())

    def test_scale_cannot_be_reselected(self):
        q = np.ones((72, 3))
        q[8] *= 1.2
        mask = np.arange(64) < 2
        obs = np.ones((2, 3))
        self.assertFalse(r.counts(q, mask, obs)['single_scale'])
        q[9] *= 1.2
        self.assertTrue(r.counts(q, mask, obs)['single_scale'])
        self.assertEqual(r.counts(q, mask, obs)['direct'], 0)
        q[8, 1] *= 1.1
        self.assertFalse(r.counts(q, mask, obs)['single_scale'])
        self.assertEqual(r.counts(q, mask, obs)['relative_close'], 2)

    def test_cost_and_slots(self):
        b, c, a = fixture()
        r.joint.capacity(b, a, r.hours.clock(20))
        tasks = a.T[:, None]*b.mix
        base = a.C.copy()
        delta = r.correction(a, b, tasks)
        np.testing.assert_allclose(delta, 0.)
        tasks[8:] = a.T[8:, None]*np.array([.45, .4, .15])
        delta = r.correction(a, b, tasks)
        self.assertEqual((base-a.C).nnz, 0)
        self.assertTrue(np.all(delta[8:, 0] > 0) and np.all(delta[8:, 2] < 0))
        z = a.x0.copy()
        lam = np.zeros_like(a.d)
        f = lambda x: r.equations(a, b, tasks, delta, x, lam)
        direction = np.sin(np.arange(z.size)+.7)
        d = 1.e-6*direction
        np.testing.assert_allclose(f(z).J@direction, (f(z+d).crit-f(z-d).crit)/2.e-6, atol=1.e-7)
        scalar = r.objective(a, b, c, tasks, z+1j*r.STEP*direction).imag/r.STEP
        weight = r.weights(a, b)[:, None]*np.r_[np.ones(6), b.feed0]
        self.assertAlmostEqual(scalar, (weight.ravel()*f(z).crit)@direction, places=10)
        tasks[0, 1] += .01
        with self.assertRaises(ValueError):
            r.correction(a, b, tasks)

    def test_lots(self):
        b, c, _ = fixture()
        for t in (b, c):
            t.stock = t.S-.09375*.1
            t.I = t.stock-.25*.1/.99
            t.T = np.full_like(t.S, .5*(.75*.1+.25*.1/.99))
        self.assertEqual(r.batch_check(b, c), {'early_only': 0, 'separate_lots': 64})
        c.I[2] += .001
        with self.assertRaises(ValueError):
            r.batch_check(b, c)

    def test_frozen_claims(self):
        result = r.read(r.PUBLIC)
        self.assertTrue(r.verify(result))
        for key, value in [('direct', 4), ('single_scale', False), ('sensitive_field', 1)]:
            bad = deepcopy(result)
            bad['counterexample']['changed'][key] = value
            with self.assertRaises(ValueError):
                r.verify(bad)
