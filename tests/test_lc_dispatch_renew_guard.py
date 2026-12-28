"""#670. Small synthetic transitions and a broadcast six-step gate census."""
from contextlib import contextmanager
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_renew_guard as guard, live_quota
from tests.test_lc_dispatch_roll_root import case


@contextmanager
def child():
    # Exercise the installed model on a tiny inherited subtree, without a solve.
    with case('both', 2) as (t, parent, choices, _):
        t.__class__ = live_quota.Quota
        t.mode, t.volume, t.unit, t.adjust = 'near', 2., .25, 1.
        t.unconstrained = MethodType(live_quota.Quota.equations, t)
        t.s = parent[1][4].copy()
        x, v = [t.s[None].copy()], [choices[1][4:5].copy()]
        for _ in range(2):
            x.append(t.move(x[-1], t.allocation(x[-1], v[-1])).reshape(-1, 27))
            v.append(np.repeat(v[-1], 8, axis=0))
        with (patch.object(guard.prior, 'H', 2), patch.object(guard, 'H', 2),
              patch.object(guard, 'BRANCHES', 144)):
            yield t, x, v


class RenewGuard(unittest.TestCase):
    def test_signed_child_replays_one_period_after_original_root(self):
        with child() as (t, x, v), guard.projection.terminal(t):
            original = t.s
            policy = [a.copy() for a in v]
            with patch.object(guard, '_check', wraps=guard._check) as checked:
                rows = guard.verify(t, x, v)
            self.assertIs(t.s, original)
            self.assertEqual([row['sign'] for row in rows], [9, 8])
            sigma, rho = t.m.p.shock_scales[3], t.m.p.shock_persistence[3]
            high, low = (call.args[1] for call in checked.call_args_list)
            for j, (a, b) in enumerate(zip(high, low, strict=True)):
                expected = np.zeros_like(a)
                expected[:, 3] = 2.*sigma*rho**(j+1)
                np.testing.assert_allclose(a-b, expected, atol=1.e-12, rtol=0.)
                np.testing.assert_array_equal(v[j], policy[j])
            for row in rows:
                self.assertEqual(row['branches'], 144)
                self.assertLessEqual(row['maxima']['state_replay'], 1.e-11)
                self.assertLessEqual(row['maxima']['initial'], 1.e-11)
                self.assertTrue(set(guard.terminal.leaf.WORKER_KEYS) <= row['maxima'].keys())
                self.assertFalse(row['passed'])  # The synthetic controls are off equilibrium.
                self.assertIn('raw', row['failed'])

    def test_requires_exact_child_and_worker_projection(self):
        with child() as (t, x, v):
            original = t.s
            with self.assertRaisesRegex(ValueError, 'projected worker'):
                guard.verify(t, x, v)
            with guard.projection.terminal(t):
                with self.assertRaisesRegex(ValueError, 'Six transitions'):
                    guard.verify(t, x[:-1], v[:-1])
                x[0][0, 18] += 1.e-13
                with self.assertRaisesRegex(ValueError, 'Exact inherited'):
                    guard.verify(t, x, v)
                x[0][0] = original
                x[1][-1, 12] += .001
                with self.assertRaises(AssertionError):
                    guard.verify(t, x, v)
                self.assertIs(t.s, original)

    def test_negative_sign_exception_restores_original_opening(self):
        with child() as (t, x, v), guard.projection.terminal(t):
            original = t.s
            before = original.copy()
            with patch.object(guard, '_check', side_effect=[{}, ArithmeticError]) as checked:
                with self.assertRaises(ArithmeticError):
                    guard.verify(t, x, v)
            self.assertEqual([call.args[3] for call in checked.call_args_list], [9, 8])
            self.assertIs(t.s, original)
            np.testing.assert_array_equal(t.s, before)

    def test_worker_floor_only_at_terminal_including_unstored_twins(self):
        screen = guard.screen
        m = SimpleNamespace(p=SimpleNamespace(debt_floors=(0., -.5, -.5)))
        states = [np.broadcast_to(0., (8**j, 27)) for j in range(7)]
        policies = [np.broadcast_to(float(j), (8**j, 32)) for j in range(7)]
        counts = {}
        m.penultimate, m.twin_error = .125, 0.

        def allocation(x, v):
            layer = int(v[0, 0])
            room = 0. if layer == 6 else m.penultimate if layer == 5 else .125
            return dict(planned=x[:, 17], next_bonds=np.broadcast_to([room, 0., 0., 0.], (len(x), 4)))

        t = SimpleNamespace(m=m, ns=27, s=states[0][0], allocation=allocation,
                            measure=lambda *_: dict(limit=0.))

        def controls(t, x, v):
            z = allocation(x, v)
            return z, {}, dict(strict=float(z['next_bonds'][0, 0]))

        def parent(t, x, z, y, u, terminal):
            # The strict #628 terminal gate must not be called here.
            self.assertFalse(terminal)
            counts['edges'] += len(x)*16
            return {}, dict(strict=float(allocation(y, u)['next_bonds'][0, 0]))

        def transition(t, x, z):
            y = np.zeros((len(x), 16, 27))
            y[:, ::2, 3] = -1.
            return y

        def detail(t, x, z):
            positive = np.full(len(x), .125)
            return dict(margins=dict(debt_W=z['next_bonds'][:, 0], debt_I=positive, debt_D=positive,
                                     urgency=positive, inv=positive, net_fee=positive, collateral=positive))

        def leaf(t, x, v, z):
            self.assertTrue(np.all(v[:, 0] == 6.))
            counts['leaves'] += len(x)
            errors = dict.fromkeys(guard.terminal.leaf.WORKER_KEYS, 0.)
            if (x[:, 3] < 0.).any():
                errors['worker_cash'] = m.twin_error
            return errors

        margins = [dict(month=j, n=8**j, nonpositive=0, over=0) for j in range(7)]

        def check():
            counts.update(leaves=0, edges=0)
            return guard._check(t, states, policies, 9, 0., t.s)

        with (patch.object(screen.accounts, 'controls', controls),
              patch.object(screen.accounts, 'detail', detail),
              patch.object(screen, 'parent', parent),
              patch.object(screen.timed, 'transition', transition),
              patch.object(screen.signed, '_innovation_error', lambda *_: 0.),
              patch.object(guard.terminal.leaf, 'leaf', leaf),
              patch.object(screen.arrival.s.d, 'margins', lambda *_: margins)):
            accepted = check()
            self.assertTrue(accepted['passed'])
            self.assertEqual(counts, dict(leaves=3*8**6, edges=599184))
            self.assertEqual(accepted['worker_binding'], 8**6)
            self.assertEqual(accepted['branches'], 599184)
            m.penultimate = 0.
            rejected = check()
            self.assertFalse(rejected['passed'])
            self.assertEqual(rejected['bad'], dict(strict=0.))
            m.penultimate, m.twin_error = .125, .001
            twin = check()
            self.assertFalse(twin['passed'])
            self.assertEqual(twin['failed'], dict(worker_cash=.001))
