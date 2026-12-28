"""#654. Small synthetic trees only, including finite failed candidates."""
from contextlib import contextmanager
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_terminal_parallel as tp, dispatch_warm_census as census
from tests.test_lc_dispatch_roll_root import case


guard = census.guard


@contextmanager
def accounts():
    def allocation(state, control):
        n = len(state)
        face = np.zeros((n, 4))
        face[:, 0] = control[:, 0]
        c = np.ones_like(face)
        c[:, 0] += state[:, 11] - .5*face[:, 0] + control[:, 1]
        return dict(next_bonds=face, consumption=c, w=np.ones(n), nw=np.ones(n),
                    bond_price=np.full(n, .5))

    def transition(t, state, z):
        child = np.zeros((len(state), 16, 27))
        child[:, :, 3] = np.arange(16)
        child[:, :, 11] = z['next_bonds'][:, :1]
        return child

    t = SimpleNamespace(s=np.zeros(27), m=SimpleNamespace(p=SimpleNamespace(debt_floors=(0.,))),
                        allocation=allocation)
    key = dict(sign=9, cover=.1, ratio=1., delta=[0., 0.])
    v = [np.zeros((8**i, 32)) for i in range(3)]
    v[0][0, 0] = .5
    v[1][:, 0] = np.arange(8)/8.
    v[2][:, 0] = .25
    x = [t.s[None].copy()]
    for u in v[:2]:
        children = transition(t, x[-1], allocation(x[-1], u))
        x.append(children[:, 1::2].reshape(-1, 27).copy())
    with (patch.object(guard, 'H', 2), patch.object(census, 'LEAF_BATCH', 5),
          patch.object(census, 'PARENT_BATCH', 3),
          patch.object(guard.screen.old, 'root', return_value=t.s),
          patch.object(guard.screen.model, 'opening', return_value=t.s),
          patch.object(guard.screen.timed, 'transition', transition)):
        yield t, key, x, v


class WarmCensus(unittest.TestCase):
    def test_stored_paths_against_real_synthetic_transitions(self):
        with case('both', 2) as (t, x, v, key), tp.terminal(t), patch.object(guard, 'H', 2):
            x[2] = t.move(x[1], t.allocation(x[1], v[1])).reshape(-1, 27)
            v[2] = np.repeat(v[1], 8, axis=0)
            result = census.audit(t, key, x, v, [0, 63])
            self.assertEqual([result[k] for k in ('nodes', 'transitions', 'leaves')], [73, 72, 64])
            for name in ('initial', 'transition', 'inheritance', 'budget', 'face'):
                self.assertLess(result[name+'_error'], 1.e-11, name)
            self.assertNotIn('passed', result)
            json.dumps(result, allow_nan=False)
            x[-1][[0, 1]] = x[-1][[1, 0]]
            changed = census.audit(t, key, x, v, [0, 63])
            self.assertGreater(changed['transition_error'], 1.e-8)
            self.assertEqual(changed['inheritance_error'], result['inheritance_error'])

    def test_exact_tolerance_cross_batch_and_still_below(self):
        with accounts() as (t, key, x, v):
            tol = guard.screen.ck.threshold('raw')
            v[-1][[0, 4, 5, 61, 62, 63], 0] = [0., -tol, tol, -2*tol, 2*tol, -3*tol]
            result = census.audit(t, key, x, v, [0, 5, 62, 63])
            for k, value in dict(previous=4, retained=2, added=1, bound=3, freed=1,
                                 still_below=1, leaf_breaches=2, leaf_min=-3*tol,
                                 floor_error=3*tol, dynamic_min=0., dynamic_nonpositive=1).items():
                self.assertEqual(result[k], value, k)
            with patch.object(census, 'LEAF_BATCH', 128), patch.object(census, 'PARENT_BATCH', 9):
                self.assertEqual(census.audit(t, key, x, v, [63, 62, 5, 0]), result)

    def test_failed_numeric_checks_are_reported_separately(self):
        with accounts() as (t, key, x, v):
            x[0][0, 2] += .125
            x[2][63, 11] += .25
            v[2][54, 1] += .0625
            result = census.audit(t, key, x, v, [1])
            self.assertEqual(result['initial_error'], .125)
            self.assertEqual(result['transition_error'], .25)
            self.assertEqual(result['inheritance_error'], .25)
            self.assertEqual(result['budget_error'], .0625)
            self.assertEqual(result['face_error'], .125)

    def test_bad_address_sign_and_incomplete_layers_rejected(self):
        with accounts() as (t, key, x, v):
            for ids in (None, [], [0, 0], [True], [1.], [-1], [64], np.array([[1]])):
                with self.subTest(ids=ids), self.assertRaises(ValueError):
                    census.audit(t, key, x, v, ids)
            with self.assertRaises(ValueError):
                census.audit(t, dict(key, sign=8), x, v, [0])
            with self.assertRaises(ValueError):
                census.audit(t, key, x[:-1], v, [0])
            v[-1][63, 31] = np.nan
            with self.assertRaises(ValueError):
                census.audit(t, key, x, v, [0])
