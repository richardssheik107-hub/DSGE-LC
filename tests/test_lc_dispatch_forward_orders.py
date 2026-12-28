"""Synthetic four-arm plans with unequal producer weights and signed surprises."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_forward_orders as orders
from tests.test_lc_dispatch_carry_states import inputs


def estimate(f, values):
    weights = f['consumption'][:, 1].reshape(-1, 8)**-2
    return np.average(values.reshape(-1, 8), axis=1, weights=weights)


def trees(j):
    args, forest = inputs(j)
    t, x, v, _, prob, X, V, U, W, Z, Y = args
    t.m.p = SimpleNamespace(beta=.98, gamma=(.5, 2., 1., 3.))
    # Store the forecast in a spare synthetic control. Change the eight
    # successor bookings so an unweighted split cannot pass the checks.
    for owner in (t, prob, forest):
        def allocate(s, u, raw=owner.allocation):
            return dict(raw(s, u), planned=u[:, 24])
        owner.allocation = allocate
    paths = dict(D=(t, x, v, j), S=(forest, U, W, 0),
                 A=(prob, X, V, j), A0=(t, Z, Y, 0))
    for owner, states, controls, i in paths.values():
        controls[i+1][:, 0] += .1*(np.arange(8**(j+1)) % 8)
        f = owner.allocation(states[i+1], controls[i+1])
        controls[i][:, 24] = estimate(f, f['q'])
        states[i+1][:, 17] = np.repeat(controls[i][:, 24], 8)
    for key, suffix in (('D', U), ('A', Z)):
        owner, states, controls, i = paths[key]
        if j == 2:
            controls[0][:, 24] = states[1][::8, 17]
        z = owner.allocation(states[i], controls[i])
        controls[i-1][:, 24] = estimate(z, z['q'])
        states[i][:, 17] = suffix[0][:, 17] = np.repeat(controls[i-1][:, 24], 8)
    return args, forest, paths


def run(args, forest):
    with patch.object(orders.carry.spot.surprise, 'Forest', return_value=forest):
        return orders.extract(*args)


class ForwardOrders(TestCase):
    def test_original_addresses_and_conditional_forecasts(self):
        for j in (1, 2):
            args, forest, paths = trees(j)
            result = run(args, forest)
            self.assertEqual(tuple(result), ('D', 'S', 'A', 'A0'))
            for key, (owner, states, controls, i) in paths.items():
                x = states[i]
                z = owner.allocation(x, controls[i])
                f = owner.allocation(states[i+1], controls[i+1])
                row = result[key]
                self.assertEqual(tuple(row), orders.FIELDS)
                self.assertTrue(all(y.shape == (8**j,) for y in row.values()))
                known = .75*z['due_next']+z['defer']+.25**2*z['c']/.9
                expected = (x[:, 4], z['q'], x[:, 17], z['planned'], z['c'], x[:, 5],
                            z['gate_out'], z['defer'], z['batch_new'], z['unassigned'],
                            known, estimate(f, f['batch_new'])-known, estimate(f, f['unassigned']),
                            f['picked'][::8], estimate(f, f['gate_out']))
                for k, value in zip(orders.FIELDS, expected, strict=True):
                    np.testing.assert_allclose(row[k], value, atol=1.e-12, rtol=0.)
                self.assertGreater(np.min(row['expected_gate']-row['committed_pickup']), 0.)
                self.assertGreater(np.max(abs(known-row['committed_pickup'])), .01)
                for field, raw in (('next_plan', 'q'), ('expected_gate', 'gate_out')):
                    self.assertGreater(np.max(abs(row[field]-f[raw].reshape(-1, 8).mean(1))), .001)
            for base, surprise in (('D', 'S'), ('A', 'A0')):
                h = result[base]['current_plan']
                np.testing.assert_array_equal(h, result[surprise]['current_plan'])
                self.assertGreater(np.max(abs(result[base]['next_plan']-result[surprise]['next_plan'])), .01)

    def test_plan_inheritance_alone_does_not_certify_optimality(self):
        for parent in (False, True):
            args, forest, _ = trees(1)
            if parent:
                args[2][0][:, 24] += .02
                args[1][1][:, 17] += .02
                args[7][0][:, 17] += .02
            else:
                args[8][0][:, 24] += .02
                args[7][1][:, 17] += .02
            with self.subTest(parent=parent), self.assertRaisesRegex(ValueError, 'Production plan'):
                run(args, forest)

    def test_bad_successors_cannot_cancel(self):
        for key in ('picked', 'gate_out', 'batch_new', 'unassigned', 'backlog'):
            args, forest, _ = trees(1)
            original = forest.allocation
            def corrupt(x, v):
                z = original(x, v)
                if x.shape[1] == 28:
                    z[key] = z[key].copy()
                    z[key][:2] += [.01, -.01]
                return z
            forest.allocation = corrupt
            with self.subTest(field=key), self.assertRaises(ValueError):
                run(args, forest)
