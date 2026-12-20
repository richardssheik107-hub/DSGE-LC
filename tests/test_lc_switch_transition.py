"""Synthetic one-step replay tests without fitted coefficients or private paths."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import switch_transition as tr
from scripts.lc_evidence.record import read


class SwitchTransition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.name = 'R116'
        cls.m, _, _ = tr.check.model(cls.name)
        cls.m.base = cls.m.center.copy()
        cls.tape = np.array([[1, 5], [1, 7]])
        x = cls.m.base.copy()
        x[18] *= 1.5
        x[:4] += cls.m.eps[1]*cls.m.p.shock_scales
        cls.root, cls.children = cls.row(x, 0, [0, 1], 1)
        cls.left, _ = cls.row(cls.children[5], 1, [0], 5)
        cls.right, _ = cls.row(cls.children[7], 1, [1], 7)

    @classmethod
    def policy(cls, x):
        # Explicitly vary both financial blocks. This rule is only test data.
        y = np.tile(cls.m.positive_anchor, (len(x), 1))
        pos = np.tile([.001, .004, -.005], (len(x), 1))
        z = cls.m.recover(x, y, pos)
        z['next_bonds'][:, :3] += np.array([.001, .002, .003])
        z['next_bonds'][:, 3] = -z['next_bonds'][:, :3].sum(axis=1)
        return z

    @classmethod
    def row(cls, x, t, paths, sign):
        z = cls.policy(x[None])
        record = dict(t=t, sign=sign, state=json.dumps(x.tolist()), cause='', paths=json.dumps(paths))
        record.update({k: float(z[k][0]) for k in [*tr.check.fields(cls.name), 'chosen']})
        return record, cls.m.successors(x[None], z)[0]

    def scan(self, rows, tape=None):
        failures, calls = [], []

        def current(x):
            calls.append(len(x))
            return self.policy(x)

        result = tr.replay(self.m, current, self.name, 'toy', 1.5,
                           self.tape if tape is None else tape, rows, failures)
        self.assertEqual(sum(calls), len(rows))
        return result, failures

    def test_shared_origin_and_actual_branch(self):
        result, failures = self.scan([self.root, self.left, self.right])
        self.assertFalse(failures)
        self.assertEqual(result['decision_max'], 0)
        self.assertEqual(result['transition_max'], 0)
        self.assertEqual((result['distinct'], result['attempted'], result['transitions']), (3, 4, 2))
        self.assertEqual(result['generated'], 48)
        self.assertEqual(len(result['links']), 21)
        self.assertEqual(len(result['decisions']), 23)
        # Changing just the next sign selects a different child, never an average.
        changed = self.tape.copy()
        changed[0, 1] = 9
        gap, _ = self.scan([self.root, dict(self.left, sign=9), self.right], changed)
        self.assertGreater(gap['transition_max'], 0.)
        with self.assertRaises(ValueError):
            self.scan([self.root, self.left, self.right], changed)

    def test_every_financial_coordinate_and_archived_decision(self):
        for i, name in enumerate(tr.PLAN['finance'], 11):
            point = json.loads(self.left['state'])
            point[i] += .001
            result, failures = self.scan([self.root, dict(self.left, state=json.dumps(point)), self.right])
            self.assertAlmostEqual(result['links'][name], .001)
            self.assertAlmostEqual(result['finance_max'], .001)
            self.assertEqual(len(failures), 1)
        changed = dict(self.root)
        labels = [*tr.check.fields(self.name), 'chosen']
        for k in labels:
            changed[k] += .002
        result, failures = self.scan([changed, self.left, self.right])
        self.assertEqual((result['failed_nodes'], result['failed_rows']), (1, 2))
        self.assertTrue(all(abs(result['decisions'][k]-.002) < 1e-14 for k in labels))
        self.assertEqual(failures[0]['paths'], '[0, 1]')

    def test_unselected_financial_children(self):
        original = self.m.successors

        def drift(x, z):
            out = original(x, z)
            out[:, 9, 15] += .005
            return out

        with patch.object(self.m, 'successors', side_effect=drift):
            result, failures = self.scan([self.root, self.left, self.right])
        self.assertEqual(result['transition_max'], 0.)
        self.assertAlmostEqual(result['wiring'], .005)
        self.assertEqual(len(failures), 3)

    def test_domain_stop_and_continuing_residual_failure(self):
        stop = dict(self.root, cause='domain',
                    raw=json.dumps(dict(message='domain', successors=self.children.tolist())))
        result, failures = self.scan([stop])
        self.assertEqual((result['stop_nodes'], result['stopped'], result['transitions']), (1, 2, 0))
        self.assertEqual(failures, [])
        with self.assertRaises(ValueError):
            self.scan([stop, self.left])
        with self.assertRaises(ValueError):
            self.scan([dict(self.root, cause='activation')])
        result, _ = self.scan([dict(self.root, cause='activation'), self.left, self.right])
        self.assertEqual(result['transitions'], 2)
        self.assertEqual(result['failed_rows'], 0)  # Matching a failed row does not repair it.

    def test_cross_batch_handoff(self):
        state = self.m.base.copy()
        state[18] *= 1.5
        rows = []
        tape = np.arange(tr.PLAN['batch']+3)[None] % 16
        for t, s in enumerate(tape[0]):
            if t == 0:
                state[:4] += self.m.eps[s]*self.m.p.shock_scales
            else:
                state = children[s]
            row, children = self.row(state, t, [0], int(s))
            rows.append(row)
        result, failures = self.scan(rows, tape)
        self.assertEqual(failures, [])
        self.assertEqual(result['transitions'], tape.size-1)

    @unittest.skipUnless(tr.OUT.is_file(), 'Frozen full replay has not yet been published')
    def test_published(self):
        tr.validate(read(tr.OUT))


if __name__ == '__main__':
    unittest.main()
