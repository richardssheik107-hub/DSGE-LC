"""#664. Check advance-information prefixes without any archives or solves."""
from contextlib import contextmanager
from types import MethodType
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_advance_problem as model, dispatch_advance_prefix as prefix
from scripts.lc_evidence import live_quota
from tests.test_lc_dispatch_roll_root import case


@contextmanager
def forest(j, near=True):
    with case('both', 2) as (t, states, controls, _):
        if near:
            t.__class__ = live_quota.Quota
            t.mode, t.volume, t.unit = 'near', 2., .25
            t.unconstrained = MethodType(live_quota.Quota.equations, t)
        # Bypass the archive-backed initializer only. The move, allocation,
        # option mapping and residuals are the actual advance model.
        p = model.Advance.__new__(model.Advance)
        p.inner, p.m, p.j = t, t.m, j
        p.start = states[0].copy()
        p.lower = p.start.copy()
        p.lower[:, 3] -= 2.*p.m.p.shock_scales[3]
        x, v = [p.start.copy()], [controls[0].copy()]
        for i in range(j):
            x.append(p.move(x[-1], p.allocation(x[-1], v[-1])).reshape(-1, 27))
            u = np.repeat(v[-1], 8, axis=0)
            u[:, 4] += np.tile(np.linspace(-.015, .02, 8), 8**i)
            v.append(u)
        cap = .5625*x[j][:, 5]/p.m.qref
        xi = .2*cap
        xi[::8], xi[1::8] = cap[::8]+.03, -.04
        v[j] = np.column_stack((v[j], xi))
        # Unused suffixes only provide the registered finite dimensions.
        for i in range(j+1, 5):
            x.append(np.broadcast_to(0., (8**i, 27+int(i == j+1))))
            v.append(np.broadcast_to(0., (8**i, 32)))
        yield p, x, v


class AdvancePrefix(unittest.TestCase):
    def test_two_extremes_prefix_counts_and_unchanged_suffix(self):
        for j in (1, 2):
            with self.subTest(target=j), forest(j) as (p, x, v):
                with patch.object(prefix.envelope, 'audit', wraps=prefix.envelope.audit) as audit:
                    errors, minima, counts, lower = prefix.audit(p, x, v)
                parents = (8**j-1)//7
                self.assertEqual(counts, dict(roots=1, depth=j, parents=parents, signed_parents=2*parents,
                                              edges=32*parents, leaves=8**j))
                audit.assert_called_once()
                _, current, z, future, raw, scaled = audit.call_args.args
                self.assertNotIn('option', z)
                self.assertEqual(current.shape, (2*8**(j-1), 27))
                self.assertEqual(future['xi'].shape, (16*len(current),))
                self.assertGreater(future['mu_upper'].max(), 0.)
                self.assertGreater(future['mu_lower'].max(), 0.)
                self.assertEqual(raw.shape, scaled.shape)
                self.assertEqual(raw.shape, (len(current), 32))
                self.assertIn('regret', errors)
                self.assertIn('collateral', minima)
                for key in ('initial', 'pair', 'transition', 'transfer', 'shock', 'advance_projection',
                            'advance_order_raw', 'advance_order_scaled', 'advance_partial', 'dispatch_queue',
                            'fold_raw', 'fold_scaled', 'stock_derivative_raw', 'e35_scaled', 'twins_scaled'):
                    self.assertLess(errors[key], 1.e-11, key)
                self.assertGreater(errors['raw'], 1.e-7)  # Off equilibrium by design.
                independent = model.prior.opening(p.inner, x, v, j)
                np.testing.assert_allclose(lower, independent, atol=1.e-12, rtol=0.)
                self.assertFalse(np.shares_memory(lower, x[j]))
                self.assertFalse(np.shares_memory(lower, p.lower))

    def test_wrong_envelope_sign_even_when_both_kernels_agree(self):
        with forest(1, near=False) as (p, x, v):
            actual = model.envelope
            with patch.object(model, 'envelope', side_effect=lambda *args: -actual(*args)):
                errors, _, _, _ = prefix.audit(p, x, v)
            self.assertLess(errors['twins_raw'], 1.e-11)
            self.assertLess(errors['advance_queue_raw'], 1.e-11)
            self.assertGreater(errors['fold_raw'], 1.e-6)
            self.assertAlmostEqual(errors['fold_raw'], errors['advance_order_raw'])
            self.assertAlmostEqual(errors['fold_raw'], errors['advance_order_scaled']*p.m.c0.spot)

    def test_prior_step_rebuilt_and_target_lower_does_not_copy_saved_state(self):
        with forest(2) as (p, x, v):
            lower = model.prior.opening(p.inner, x, v, 2)
            x[2][-1, 12] += .125
            call = p.equations

            def damaged(state, z, f, scaled, full=False):
                rows = call(state, z, f, scaled, full)
                if full and 'option' not in f and scaled:
                    rows[0, 8] += .25
                return rows

            p.equations = damaged
            errors, _, _, rebuilt = prefix.audit(p, x, v)
            self.assertAlmostEqual(errors['transition'], .125)
            self.assertAlmostEqual(errors['fold_scaled'], .25)
            np.testing.assert_allclose(rebuilt, lower, atol=1.e-12, rtol=0.)

    def test_rejects_malformed_calendar_and_detects_wrong_collateral_start(self):
        with forest(1) as (p, x, v):
            with self.assertRaises(ValueError):
                prefix.audit(p, x, [v[0], v[1][:, :32], *v[2:]])
            with self.assertRaises(ValueError):
                prefix.audit(p, [*x[:2], x[2][:, :27], *x[3:]], v)
            p.lower[:, 3] += .001
            errors, _, _, _ = prefix.audit(p, x, v)
            self.assertAlmostEqual(errors['initial'], .001)
            self.assertGreater(errors['transition'], 0.)
