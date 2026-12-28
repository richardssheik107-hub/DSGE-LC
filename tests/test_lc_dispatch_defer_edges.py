"""Synthetic transitions on the original allocation, without reading a tree."""
from contextlib import contextmanager
import json
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_defer_edges as edges, dispatch_defer_problem as model
from tests.test_lc_dispatch_roll_root import case


class Synthetic:
    """Zero deferral recovers the original model, but keeps the new column layout."""
    def __init__(self, t, x):
        self.inner = t
        self.lower = x.copy()
        self.lower[:, 3] -= 2.*t.m.p.shock_scales[3]*(1.+t.m.p.shock_persistence[3])

    def allocation(self, x, v):
        t = self.inner
        z = t.allocation(x[:, :27], v[:, :32])
        z['backlog'] = x[:, 27] if x.shape[1] == 28 else np.zeros(len(x))
        z['defer'] = v[:, 32]*t.m.qref if v.shape[1] == 33 else np.zeros(len(x))
        z['root_marker'] = np.full(len(x), float(v.shape[1] == 33))
        return z

    def move(self, x, z):
        y = self.inner.move(x[:, :27], z)
        if z['root_marker'][0]:
            carried = np.broadcast_to(z['defer'][:, None, None], (len(x), 8, 1))
            y = np.concatenate((y, carried), axis=2)
        return y

    def equations(self, x, z, future, scaled, full=False):
        t = self.inner

        def one(f):
            r = t.equations(x[:, :27], z, f, scaled)
            if t.mode == 'near':
                src = edges.screen.risk.src
                p = src.projected(z['h'], z['forward'], src.values(t.m, z, f), t.volume, t.unit)
                r[:, 10:13] = p/[t.m.c0.spot, t.m.c0.q, t.m.c0.q] if scaled else p
            return np.column_stack((r, z['defer'])) if z['root_marker'][0] else r

        if full:
            return .5*sum(one({k: a[j::2] for k, a in future.items()}) for j in (0, 1))
        return one(future)


@contextmanager
def forest(depth=2, mode='free'):
    with case('both', 2) as (t, states, controls, _):
        t.mode, t.volume, t.unit = mode, 2., .25
        problem = Synthetic(t, states[1])
        x = [states[1]]
        v = [np.column_stack((controls[1], np.zeros(8)))]
        for j in range(depth):
            y = problem.move(x[j], problem.allocation(x[j], v[j]))
            x.append(y.reshape(-1, y.shape[-1]))
            u = np.repeat(v[j][:, :32], 8, axis=0)
            u[:, 4] += np.tile(np.linspace(-.001, .001, 8), len(v[j]))
            v.append(u)
        yield problem, x, v


class DeferEdges(unittest.TestCase):
    def test_nonzero_delays_through_both_registered_horizons(self):
        with case('both', 2) as (t, x, v, _):
            t.adjust = 1.
            x, v = x[:2], v[:2]
            for _ in range(3):
                x.append(t.move(x[-1], t.allocation(x[-1], v[-1])).reshape(-1, 27))
                v.append(np.repeat(v[-1], 8, axis=0))
            for target in (1, 2):
                with self.subTest(target=target):
                    problem = model.Forest(t, x, v, target)
                    problem.seed[0][:, 32] = np.linspace(.001, .002, 8**target)
                    X, V = problem.init(4-target, problem.seed)
                    errors, low, counts = edges.audit(problem, X, V)
                    self.assertEqual(counts['edges'], 32*(4096-8**target)//7)
                    self.assertEqual(counts['leaves'], 4096)
                    self.assertTrue(np.isfinite(list(low.values())).all())
                    for key in ('initial', 'transition', 'pair', 'defer_pickup', 'defer_credit',
                                'dispatch_pickup', 'dispatch_shadow', 'dispatch_order', 'dispatch_queue',
                                'fold_raw', 'fold_scaled', 'twins_raw', 'twins_scaled'):
                        self.assertLess(errors[key], 1.e-11, key)

    def test_unstored_collateral_sibling_cannot_disagree_on_spot(self):
        with forest() as (p, x, v):
            allocate = p.allocation

            def changed(state, control):
                z = allocate(state, control)
                if len(state) == 16*2*8 and state.shape[1] == 28:
                    z['spot'] = z['spot'].copy()
                    z['spot'][0] += .25
                return z

            p.allocation = changed
            errors, _, _ = edges.audit(p, x, v)
            self.assertAlmostEqual(errors['pair'], .25)
            self.assertGreater(errors['twins_raw'], 1.e-7)

    def test_rebuilds_each_parent_including_positive_and_negative_terminals(self):
        with forest(mode='near') as (p, x, v):
            with patch.object(edges.book, 'audit', wraps=edges.book.audit) as audit:
                errors, low, counts = edges.audit(p, x, v)
            self.assertEqual(counts, dict(depth=2, roots=8, parents=72, signed_parents=144,
                                          edges=2304, leaves=512))
            self.assertEqual(sum(len(c.args[1]) for c in audit.call_args_list), 2*(72+512))
            for name in ('initial', 'transition', 'queue', 'shock', 'transfer', 'pair',
                         'valuation', 'dispatch_order', 'dispatch_queue', 'dispatch_pickup',
                         'e35_raw', 'stock_derivative_scaled', 'twins_raw', 'fold_raw', 'fold_scaled'):
                self.assertLess(errors[name], 1.e-11, name)
            self.assertIn('regret', errors)
            self.assertIn('collateral', low)
            self.assertGreater(errors['raw'], 1.e-7)  # Deliberately off equilibrium.
            json.dumps((errors, low, counts), allow_nan=False)

    def test_independent_rebuild_detects_omitted_edge_and_wrong_extra_control(self):
        with forest() as (p, x, v):
            x[-1][-1, 11] += .125
            x[1][0, 27] += .25
            p.lower[-1, 1] += .0625
            errors, _, _ = edges.audit(p, x, v)
            self.assertAlmostEqual(errors['transition'], .25)
            self.assertAlmostEqual(errors['initial'], .0625)

    def test_corrupt_signed_equations_at_nonroot_and_root(self):
        with forest() as (p, x, v):
            original = p.equations

            def broken(state, z, f, scaled, full=False):
                r = original(state, z, f, scaled, full)
                if full and state.shape[1] == 28 and not scaled:
                    r[0, 8] += .125
                if full and r.shape[1] == 33 and scaled:
                    r[0, 32] += .25
                return r

            p.equations = broken
            errors, _, _ = edges.audit(p, x, v)
            self.assertAlmostEqual(errors['fold_raw'], .125)
            self.assertAlmostEqual(errors['twins_scaled'], .25)

    def test_real_backlog_replaces_only_unmade_units_in_order_derivatives(self):
        with forest() as (p, x, v):
            t = p.inner
            m = t.m
            z = p.allocation(x[0], v[0])
            y = m.successors(x[0], z).reshape(-1, 27)
            f = p.allocation(y, np.repeat(v[1], 2, axis=0))
            move = .01*x[0][:, 5]
            z['defer'] = move
            f['backlog'] = np.repeat(move, 16)
            for row in (z, f):
                row['picked'] += row['backlog']-row['defer']
                unit = m.p.alpha_c*row['pb']*row['yb']/row['picked']
                row['queue_shadow'] = row['shadow_due']+m.p.beta*m.loss*m.pickup_r*unit/m.late
            full = {k: a.reshape(8, 16, *a.shape[1:]) for k, a in f.items()}
            order, queue, checks = edges._orders(m, x[0], z, full)
            eq = m.conditions(x[0], z, full, False, m.prob).reshape(8, 26)
            self.assertLess(max(checks.values()), 1.e-11)
            np.testing.assert_allclose(eq[:, [5, 20]], np.column_stack((order, queue)), atol=1.e-12, rtol=0.)

    def test_reject_malformed_backlog_control_and_probability(self):
        with forest() as (p, x, v):
            with self.assertRaises(ValueError):
                edges.audit(p, [x[0], x[1][:, :27], x[2]], v)
            with self.assertRaises(ValueError):
                edges.audit(p, x, [v[0][:, :32], *v[1:]])
            p.inner.prob[0] += .01
            with self.assertRaises(ValueError):
                edges.audit(p, x, v)
