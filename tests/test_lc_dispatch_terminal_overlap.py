"""Synthetic reduced d6 addresses with no archived choices or terminal solve."""
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_terminal_overlap as overlap


N = 8**6
TOL = overlap.guard.screen.ck.threshold('raw')


def fixture():
    x = [np.broadcast_to(np.zeros(27), (8**j, 27)) for j in range(7)]
    v = [np.broadcast_to(np.full(32, float(j)), (8**j, 32)) for j in range(7)]
    # The only materialized column is the row address. All other columns are views.
    x[-1] = np.broadcast_to(np.arange(N, dtype=float)[:, None], (N, 27))
    slack = np.full(N, .2)
    calls = []

    def allocation(state, controls):
        if not (0 < len(state) <= overlap.BATCH and np.all(controls[:, 0] == 6)):
            raise AssertionError('Only terminal slices are admissible')
        calls.append(len(state))
        debt = np.zeros((len(state), 4))
        debt[:, 0] = slack[state[:, 0].astype(int)]
        return dict(next_bonds=debt)

    t = SimpleNamespace(m=SimpleNamespace(p=SimpleNamespace(debt_floors=(0., -.5, -.5))),
                        allocation=allocation)
    previous = [*range(251), overlap.BATCH-1, overlap.BATCH, N-1]
    return t, x, v, previous, slack, calls


class TerminalOverlap(unittest.TestCase):
    def test_endpoints_batch_boundaries_and_new_locations(self):
        t, x, v, old, slack, calls = fixture()
        slack[old] = 0.
        slack[[0, overlap.BATCH-1]] = [-TOL, TOL]
        slack[overlap.BATCH] = np.nextafter(TOL, np.inf)
        slack[N-2] = 0.
        result = overlap.inspect(t, x, v, np.array(old[::-1]))
        self.assertEqual(result, dict(previous=254, bound=254, retained=253, added=1, freed=1,
                                      floor_error=TOL))
        self.assertTrue(all(type(result[k]) is int for k in result if k != 'floor_error'))
        self.assertIs(type(result['floor_error']), float)
        self.assertEqual(sum(calls), N)
        self.assertGreater(len(calls), 1)

    def test_deeper_breach_does_not_look_like_a_release(self):
        t, x, v, old, slack, _ = fixture()
        slack[old[-1]] = -2*TOL
        slack[old[2]] = .5*TOL
        slack[N-2] = -.04
        report = overlap.inspect(t, x, v, old)
        self.assertEqual(report, dict(previous=254, bound=1, retained=1, added=0,
                                      freed=252, floor_error=.04))

    def test_face_value_less_floor_and_no_dynamic_counts(self):
        t, x, v, old, slack, _ = fixture()
        t.m.p.debt_floors = (-.5, -.5, -.5)
        slack[N-1] = -.5
        self.assertEqual(overlap.inspect(t, x, v, old),
                         dict(previous=254, bound=1, retained=1, added=0, freed=253, floor_error=0.))

    def test_reject_missing_duplicate_noninteger_and_invalid_addresses(self):
        t, x, v, old, _, calls = fixture()
        for bad in (None, [], old[:-1], old+[N-2], np.asarray(old)[:, None],
                    *([entry, *old[1:]] for entry in (1, -1, N, False, np.bool_(False), 0., None))):
            with self.assertRaises(ValueError):
                overlap.inspect(t, x, v, bad)
        self.assertFalse(calls)

    def test_shape_and_finiteness_cover_every_layer_and_computed_slack(self):
        t, x, v, old, slack, calls = fixture()
        corrupt = v.copy()
        corrupt[1] = corrupt[1].copy()
        corrupt[1][2, 4] = np.nan
        for a, b in ((x[:-1], v[:-1]), (x, corrupt), (x, [*v[:-1], v[-1][1:]]),
                     ([x[0][:, :-1], *x[1:]], v), (x, [None, *v[1:]])):
            with self.assertRaises(ValueError):
                overlap.inspect(t, a, b, old)
        self.assertFalse(calls)
        slack[0] = np.inf
        with self.assertRaises(ValueError):
            overlap.inspect(t, x, v, old)
        t.allocation = lambda s, u: dict(next_bonds=np.zeros((1, 4)))
        with self.assertRaises(ValueError):
            overlap.inspect(t, x, v, old)
