"""Portable checks of the C to D tree exchange. No private coefficients or fitting."""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import turn_joint as j


def example(arm, policy):
    mask = [False]*j.t.R
    u = np.zeros((j.t.R, j.t.D))
    u[0, 0] = arm
    trial = dict(target=True, start_active=mask, requested=mask.copy(), controls=u.tolist(),
                 history=[dict(size=1e-7), dict(size=0.)], derivatives=[1e-14])
    return dict(ratio=j.GRID[arm], draw=None, arm=arm, policy=policy, target=True, trials=[trial])


@dataclass
class State:
    inventory_prev: float
    z: np.ndarray
    date: int


class TestTurnJoint(unittest.TestCase):
    def test_common_grid_and_guesses(self):
        self.assertEqual(j.GRID, [0, .154, .1545, .20, .25, .35, .50])
        self.assertEqual(sorted(j.ORDER), list(range(7)))
        self.assertEqual(len(set(j.NAMES)), 7)
        self.assertEqual(j.t.PLAN['target'], 1e-10)
        for arm in j.ORDER:
            a = example(arm, 'C')
            u, mask = j.controls(a, arm, 'C')
            self.assertEqual((u.size, mask.size, u[0, 0]), (1387, 73, arm))
            with self.assertRaises(ValueError):
                j.controls(a, arm, 'D')
            with self.assertRaises(ValueError):
                j.controls(a, (arm+1) % 7, 'C')

    def test_reject_partial_tree_and_switch(self):
        for key, value in [('target', False), ('history', [dict(size=1.01e-10)]),
                           ('requested', [True]+[False]*72), ('controls', [[np.nan]*19]*73)]:
            rec = example(0, 'D')
            rec['trials'][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                j.controls(rec, 0, 'D')
        with self.assertRaisesRegex(ValueError, 'dedicated D'):
            j.run(Path('.'), Path('lab'), Path('lab/扩展重解/联立'), 1)

    def test_frozen_coefficients_not_basis_name(self):
        fit = j.trainer.fit
        variant = j.trainer.PLAN['variant']
        v = np.arange(fit.size(variant), dtype=float)
        m = SimpleNamespace(variant=variant, weights=fit.w.unroll(v[:fit.COMMON]),
                            extra=v[fit.COMMON:].copy(), branch_count=16, prob=np.full(16, 1/16))
        with patch.object(j.np, 'load', return_value=v):
            j.match(m, Path('lab'))
            m.extra[-1] += 1.
            with self.assertRaises(ValueError):
                j.match(m, Path('lab'))
            m.extra[-1] -= 1.
            m.weights[0, 0] += 1.
            with self.assertRaises(ValueError):
                j.match(m, Path('lab'))

    def test_seed_only_initializes_solver_and_failure_is_saved(self):
        model = SimpleNamespace(c0=SimpleNamespace(q=2.), base=np.zeros(4))
        spec = dict(policy='D', freeze='stamp', seeds={k: 'C'+k for k in j.NAMES})
        lab = Path('lab')
        out = lab/'转向重解/联立'
        saved = {}

        def regime(m, x, opening, mask, u):
            self.assertIs(m, model)
            self.assertEqual(opening, 2*j.GRID[arm])
            self.assertEqual(u[0, 0], arm)
            self.assertFalse(mask.any())
            if arm == 6:
                raise FloatingPointError('forced failure')
            return dict(target=True, trials=[])

        with (patch.object(j, 'context', (model, lab, spec), create=True), patch.object(Path, 'exists', return_value=False),
              patch.object(j, 'read', lambda p: example(j.NAMES.index(p.name), j.seed.PLAN['weights'])),
              patch.object(j, 'digest', lambda p: ('D' if p.parent == out else 'C')+p.name),
              patch.object(j.d, 'dump', saved.__setitem__), patch.object(j.t, 'regime', regime),
              patch('builtins.print')):
            for arm in j.ORDER:
                key, checksum = j.solve((arm, out))
                self.assertEqual(checksum, 'D'+key)
                result = saved[out/key]
                self.assertEqual(result['seed'], 'C'+key)
                self.assertEqual(result['policy'], 'D')
                self.assertIs(result['target'], arm != 6)
        self.assertEqual(len(saved), 7)
        self.assertEqual(saved[out/j.NAMES[6]]['error'], 'forced failure')

    def test_replay_keeps_all_histories_and_no_placeholder_shock(self):
        # Mock the numerical tree, leaving the actual loops, metadata, replay
        # threshold, case labels, pre-shock convention and level traces in place.
        lab = Path('lab')
        spec = dict(policy='D', freeze='stamp', seeds={k: 'C'+k for k in j.NAMES})
        saved = {'design.json': spec, 'index.json': dict(**spec, files={k: k for k in j.NAMES})}
        for arm, key in enumerate(j.NAMES):
            saved[key] = {**example(arm, 'D'), **j.metadata(arm, spec)}
        m = SimpleNamespace(base=np.zeros(4), c0=SimpleNamespace(q=2.), eps=range(16), p=None,
                            unpack_state=lambda x: State(0., x, 0),
                            pack_state=lambda s: np.r_[s.z, s.inventory_prev, s.date])

        def transition(s, c, e, p):
            return State(c.inventory, 16*s.z+e, s.date+1)

        def choice(model, s, key, layers, masks):
            self.assertEqual(len(key), s.date)
            return SimpleNamespace(inventory=0., spot=s.date+s.inventory_prev)

        class Tree:
            loss = 0.

            def __init__(self, model, x, opening, mask):
                self.mask = mask

            def __call__(self, u):
                return np.array([self.loss])

            def update(self, u):
                return self.mask, None

        with (patch.object(j, 'design', return_value=spec), patch.object(j, 'match'),
              patch.object(j, 'read', lambda p: saved[p.name]), patch.object(j, 'digest', lambda p: p.name),
              patch.object(j, 'next_state', transition), patch.object(j.t, 'Tree', Tree),
              patch.object(j.path.check, 'choice', choice), patch.object(j.path, 'KEYS', {'P': 'spot'})):
            rules, cases = j.reconstructed(m, lab)
            self.assertEqual(len(rules), 7)
            self.assertEqual(len(cases), 1792)
            for arm, ratio in enumerate(j.GRID):
                self.assertEqual(rules[arm]['solution'], j.NAMES[arm])
                for n in range(256):
                    row = cases[f'{arm}_{n}']
                    self.assertEqual(row['pair'], list(divmod(n, 16)))
                    self.assertEqual(row['levels']['P'], [2*ratio, 1., 2.])
                    self.assertEqual(row['state'], [n]*4+[0., 3])
            Tree.loss = 2e-10
            with self.assertRaisesRegex(ValueError, 'replay'):
                j.reconstructed(m, lab)
            Tree.loss = 0.
            saved[j.NAMES[-1]]['target'] = False
            with self.assertRaisesRegex(ValueError, 'Joint arm'):
                j.reconstructed(m, lab)


if __name__ == '__main__':
    unittest.main()
