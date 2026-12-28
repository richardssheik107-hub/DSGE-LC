"""#670. Fixed-state leaf updates on synthetic inputs only."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_renew_local as local
from scripts.lc_evidence import dispatch_model, dispatch_terminal_parallel as terminal
from tests.test_lc_dispatch_integration import synthetic


class Leaf(local.tree.Tree):
    """Use the canonical block on a coupled system with a known solution."""

    def __init__(self):
        self.ns, self.nu = 27, 32
        self.probes = []

    def residual(self, x, v, scaled=True):
        if np.iscomplexobj(v):
            self.probes.append((x.copy(), v.copy()))
        gap = v-x[:, :1]*np.arange(1, 33)
        return gap+.125*np.roll(gap, 1, axis=1)


def sample(n):
    x = np.zeros((n, 27))
    x[:, 0] = np.arange(1, n+1)/128.
    v = np.full((n, 32), -.25)
    return x, v


class RenewLocal(unittest.TestCase):
    def test_fixed_states_and_exactly_one_perturbation_per_control(self):
        t = Leaf()
        x, v = sample(4)
        x.setflags(write=False)
        v.setflags(write=False)
        job = local.Local(t)
        update, response = job.block(x, v, None)
        self.assertIsNone(response)
        np.testing.assert_allclose(update, x[:, :1]*np.arange(1, 33)-v, atol=1.e-13, rtol=0.)
        (state, control), (reference, _) = t.probes
        self.assertTrue(np.iscomplexobj(state))
        np.testing.assert_array_equal(state, np.repeat(x, 33, axis=0))
        np.testing.assert_array_equal(control.real, np.repeat(v, 33, axis=0))
        expected = np.tile(np.eye(33, 32), (len(v), 1))*local.tree.P['step']
        np.testing.assert_array_equal(control.imag, expected)
        # The usual block still probes all 27 state columns for the three checks.
        np.testing.assert_array_equal(reference.real[::60], x[[0, 2, 3]])
        self.assertEqual((job.calls, job.verified), (1, 3))
        self.assertLessEqual(job.parity, 1.e-10)

    def test_original_projected_block_on_both_worker_faces(self):
        t, x, v = synthetic(2)
        with dispatch_model.installed(t, 'both'), terminal.terminal(t):
            x[0, 11] -= 1.
            v[:, 4] = [-.01, .005]
            room = t.allocation(x, v)['next_bonds'][:, 0]-t.m.p.debt_floors[0]
            self.assertLess(room[0], 0.)
            self.assertGreater(room[1], 0.)
            self.assertLess(t.residual(x, v)[0, 10], 0.)
            reference, response = t.block(x, v, None)
            self.assertEqual(response.shape, (2, 32, 27))
            job = local.Local(t)
            step, unused = job.block(x, v, None)
            self.assertIsNone(unused)
            np.testing.assert_allclose(step, reference, atol=1.e-10, rtol=0.)
            self.assertEqual(job.verified, 2)
            self.assertNotIn('block', vars(t))

    def test_prespecified_full_block_cadence_and_short_tail(self):
        t = Leaf()
        job = local.Local(t)
        x, v = sample(84)
        job.block(x, v, None)
        self.assertEqual((job.calls, job.verified), (1, 3))
        np.testing.assert_array_equal(t.probes[-1][0].real[::60], x[[0, 42, 83]])
        job.calls = 255
        job.block(x, v, None)
        self.assertEqual((job.calls, job.verified), (256, 3))
        job.block(x, v, None)
        self.assertEqual((job.calls, job.verified), (257, 6))
        job.block(x[:1], v[:1], None)
        self.assertEqual(job.verified, 7)

    def test_initialize_reports_only_active_blocks_and_preserves_inputs(self):
        t = Leaf()
        x, v = sample(86)
        target = x[:, :1]*np.arange(1, 33)
        v[5] = target[5]
        x0, v0 = x.copy(), v.copy()
        solved, report = local.initialize(t, x, v)
        self.assertTrue(report['converged'])
        self.assertEqual(report['active'], [85, 0])
        self.assertEqual((report['blocks'], report['verified']), (2, 4))
        self.assertLessEqual(report['parity'], 1.e-10)
        np.testing.assert_allclose(solved, target, atol=1.e-12, rtol=0.)
        np.testing.assert_array_equal(x, x0)
        np.testing.assert_array_equal(v, v0)
        _, settled = local.initialize(t, x, target)
        self.assertEqual((settled['blocks'], settled['verified'], settled['parity']), (0, 0, 0.))

    def test_rejects_dynamic_use_noncanonical_blocks_and_wrong_widths(self):
        x, v = sample(1)
        t = Leaf()
        job = local.Local(t)
        for controls, child in ((v, object()), (v[:, :-1], None)):
            with self.assertRaisesRegex(ValueError, 'Fixed-state leaf'):
                job.block(x, controls, child)
        self.assertEqual(t.probes, [])
        for field, value in (('ns', 26), ('nu', 33), ('block', t.block)):
            invalid = Leaf()
            setattr(invalid, field, value)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'Canonical'):
                local.Local(invalid)

    def test_diverging_reference_aborts_before_counting_verification(self):
        t = Leaf()
        job = local.Local(t)
        original = t.residual
        # Simulate a change in the reference equations after the local capture.
        t.residual = lambda x, v: original(x, v)+.001
        x, v = sample(2)
        with self.assertRaisesRegex(ValueError, 'Original full derivative'):
            job.block(x, v, None)
        self.assertGreater(job.parity, 1.e-10)
        self.assertEqual((job.calls, job.verified), (0, 0))
