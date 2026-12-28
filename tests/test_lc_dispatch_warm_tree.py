"""#654. In-memory snapshots and synthetic solver contracts only."""
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import hashlib
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts.lc_evidence import dispatch_warm_tree as job


ROOT = job.ROOT.parent/'synthetic654'
FOLDER = ROOT/'runs654/pair4'
BACKUP = ROOT/'steps654/pair4'


class WarmTree(unittest.TestCase):
    def setUp(self):
        self.files = {}
        self.head = dict(id=654, pair=4, sha256_lf='sources', initialization=dict(converged=True),
                         first=dict(limit=.25))
        self.first = dict(alpha=0., **self.head['first'])
        self.t = SimpleNamespace(trace=[self.first], eliminate=Mock(return_value='update'))

        def save(path, record):
            self.assertNotIn(path, self.files)
            self.files[path] = deepcopy(record)

        @contextmanager
        def capture(path, mode):
            self.assertEqual(mode, 'xb')
            with io.BytesIO() as sink:
                yield sink
                save(path, sink.getvalue())

        self.enterContext(patch.object(job, 'read', side_effect=lambda p: deepcopy(self.files[p])))
        self.enterContext(patch.object(job, 'write_json', side_effect=save))
        self.enterContext(patch.object(job, 'digest', side_effect=self.digest))
        self.enterContext(patch.object(job, 'fingerprints', return_value='sources'))
        self.enterContext(patch.object(job.six.d5.model, 'installed', return_value=nullcontext()))
        self.enterContext(patch.object(job.tp, 'terminal', return_value=nullcontext()))
        self.capture = capture

    def digest(self, path):
        data = self.files[path]
        return hashlib.sha256(data if isinstance(data, bytes) else repr(data).encode()).hexdigest()

    def test_prepare_routes_to_original_then_changes_only_terminal_controls(self):
        self.files[job.REG] = dict(id=654)
        for pair in (4, 5):
            with self.subTest(pair=pair):
                folder = ROOT/'runs636'/f'pair{pair}'
                self.files[folder/'tree.npz'] = b'old'
                self.files[folder/'trial.json'] = dict(sha=self.digest(folder/'tree.npz'))
                self.files[folder/'review.json'] = dict(passed=False)
                source = ROOT/f'violation637_{pair}.json'
                self.files[source] = dict(id=637)
                key = dict(sign=2*pair+1)
                # Exercise the registered address count using one broadcast scalar.
                v = [np.zeros((1, 1)) for _ in range(6)]+[np.broadcast_to(0., (8**6, 1))]
                w = np.broadcast_to(.25, v[-1].shape)
                x = [object() for _ in v]
                self.t.lam = 1.
                self.t.init = Mock(return_value=(x, list(v)))
                self.t.measure = Mock(return_value=dict(raw=[0.], score=[1.e-12], limit=.1))
                tag = dict(source=self.digest(source), offending=1, initial_peak=.1, derivative=0.)
                report = dict(initial=.1, limit=1.e-12, converged=True)
                with (patch.object(job.old.previous, 'prepare') as a,
                      patch.object(job.old, 'prepare') as b,
                      patch.object(job.six, 'layout'),
                      patch.object(job.warm, 'initialize', return_value=(w, report)) as warm):
                    active, unused = (a, b) if pair == 4 else (b, a)
                    active.return_value = self.t, key, v, tag
                    _, _, controls, head = job.prepare('base', ROOT, pair, 'B')
                    unused.assert_not_called()
                    active.assert_called_once_with('base', ROOT, *(() if pair == 4 else (pair,)), 'B')
                    self.t.init.assert_called_once_with(6, v)
                    warm.assert_called_once_with(self.t, x[-1], v[-1])
                    self.assertTrue(all(u is v[j] for j, u in enumerate(controls[:-1])))
                    self.assertIs(controls[-1], w)
                    self.assertIs(self.t.measure.call_args.args[1], controls)
                    self.assertEqual(head['initialization']['control_sha'], hashlib.sha256(w.tobytes()).hexdigest())
                    self.assertEqual(head['parent_sha'], self.digest(folder/'tree.npz'))
                    self.assertEqual(head['prior'], self.digest(folder/'review.json'))
                    self.files[folder/'tree.npz'] = b'changed'
                    with self.assertRaisesRegex(ValueError, 'Authentic original'):
                        job.prepare('base', ROOT, pair, 'B')
                    warm.assert_called_once()

    def test_snapshots_precede_elimination_and_restore_on_error(self):
        self.files[FOLDER/'registration.json'] = self.head
        original = self.t.eliminate
        x, v = [np.array([j]) for j in range(7)], [np.array([-j]) for j in range(7)]
        with patch.object(Path, 'open', self.capture):
            with self.assertRaises(ArithmeticError), job.snapshots(self.t, BACKUP, FOLDER):
                self.assertEqual(self.t.eliminate(x, v), 'update')
                v[3][0] = 12
                self.t.trace.append(dict(alpha=.5, limit=.125))
                original.side_effect = ArithmeticError
                self.t.eliminate(x, v)
        self.assertIs(self.t.eliminate, original)
        for j, expected in enumerate((-3, 12)):
            path = BACKUP/f'step{j:02d}.npz'
            self.assertEqual(self.files[path.with_suffix('.json')],
                             dict(step=j, sha=self.digest(path), trace=self.t.trace[:j+1],
                                  source=self.digest(FOLDER/'registration.json')))
            with np.load(io.BytesIO(self.files[path]), allow_pickle=False) as data:
                self.assertEqual(set(data.files), {f'{k}{i}' for k in 'xv' for i in range(7)})
                self.assertEqual(data['v3'][0], expected)
                self.assertEqual(data['x3'][0], 3)

    def test_mismatch_blocks_snapshot_before_any_elimination(self):
        self.files[FOLDER/'registration.json'] = dict(first=dict(limit=.3))
        with patch.object(Path, 'open', self.capture), job.snapshots(self.t, BACKUP, FOLDER):
            with self.assertRaisesRegex(ValueError, 'complete initialized'):
                self.t.eliminate([], [])
        self.t.eliminate.assert_not_called()
        self.assertEqual(len(self.files), 1)

    def replay(self):
        self.files[FOLDER/'registration.json'] = deepcopy(self.head)
        self.files[FOLDER/'trial.json'] = dict(trace=[deepcopy(self.first)])
        self.files[FOLDER/'kernel.json'] = dict(counts=dict(updates=1))
        self.files[FOLDER/'audit.json'] = dict(passed=False, error='ArithmeticError')
        self.files[BACKUP/'step00.npz'] = b'input'
        self.files[BACKUP/'step00.json'] = dict(step=0, sha=self.digest(BACKUP/'step00.npz'),
                                                source=self.digest(FOLDER/'registration.json'),
                                                trace=[deepcopy(self.first)])
        self.prepare = self.enterContext(patch.object(job, 'prepare', return_value=(self.t, {}, [], self.head)))
        self.correct = self.enterContext(patch.object(job.six, 'correct'))
        self.inspect = self.enterContext(patch.object(job.old, 'inspect',
                                         return_value=deepcopy(self.files[FOLDER/'audit.json'])))
        self.signed = self.enterContext(patch.object(job.six, 'signed'))
        self.enterContext(patch.object(job, 'private_directory', side_effect=lambda path: path))
        self.enterContext(patch.object(Path, 'exists', lambda p: p == FOLDER or p in self.files))
        self.enterContext(patch.object(Path, 'glob', lambda p, pat:
                                       [f for f in self.files if f.parent == p and f.match(pat)]))

    def test_b_reconstructs_and_signs_a_failed_outcome_without_solving(self):
        self.replay()
        job.run('base', ROOT, 4, 'verify', 1)
        self.prepare.assert_called_once_with('base', ROOT, 4, 'B')
        self.inspect.assert_called_once_with(self.t, FOLDER, {})
        self.correct.assert_not_called()
        self.signed.assert_called_once_with(FOLDER, self.head)
        self.assertEqual(self.files[FOLDER/'review.json'],
                         dict(edition='B', source=self.digest(FOLDER/'registration.json'),
                              audit=self.digest(FOLDER/'audit.json'), passed=False))

    def test_a_solves_once_b_rechecks_without_updating_controls(self):
        self.replay()
        self.files = {}
        self.inspect.return_value = dict(passed=True, checks=[dict(sign=9), dict(sign=8)])
        solve = self.enterContext(patch.object(job.tp, 'installed',
                                  return_value=nullcontext(dict(updates=1))))
        self.enterContext(patch.object(Path, 'open', self.capture))
        self.enterContext(patch.object(Path, 'exists',
                          lambda p: p in self.files or any(f.parent == p for f in self.files)))

        def correct(t, folder, seed):
            self.assertEqual(t.eliminate([np.zeros(1)], [np.ones(1)]), 'update')
            t.trace.append(dict(alpha=.5, limit=1.e-12))
            job.write_json(folder/'trial.json', dict(trace=t.trace))

        self.correct.side_effect = correct
        job.run('base', ROOT, 4, 'run', 1)
        self.assertNotIn(FOLDER/'review.json', self.files)
        self.signed.assert_not_called()
        job.run('base', ROOT, 4, 'verify', 1)
        self.assertEqual([c.args[-1] for c in self.prepare.call_args_list], ['A', 'B'])
        self.correct.assert_called_once()
        solve.assert_called_once()
        self.assertEqual(self.inspect.call_count, 2)
        self.signed.assert_called_once_with(FOLDER, self.head)
        self.assertIs(self.files[FOLDER/'review.json']['passed'], True)

    def test_failed_initialization_stops_before_coupled_solver(self):
        self.head['initialization']['converged'] = False
        self.replay()
        self.files = {FOLDER/'registration.json': self.head}
        with self.assertRaisesRegex(ValueError, 'Failed initializer'):
            job.run('base', ROOT, 4, 'run', 1)
        self.prepare.assert_called_once_with('base', ROOT, 4, 'A')
        self.correct.assert_not_called()
        self.inspect.assert_not_called()
        self.signed.assert_not_called()

    def test_independent_replay_rejects_checkpoint_and_receipt_drift(self):
        self.replay()
        for p, change in ((FOLDER/'registration.json', dict(pair=5)),
                          (FOLDER/'trial.json', dict(trace=[dict(alpha=0., limit=.3)])),
                          (BACKUP/'step00.json', dict(source='other')),
                          (BACKUP/'step00.json', dict(trace=[])),
                          (FOLDER/'kernel.json', dict(counts=dict(updates=0))),
                          (BACKUP/'step00.npz', b'changed'),
                          (FOLDER/'audit.json', dict(passed=True))):
            with self.subTest(path=p, change=change):
                old = self.files[p]
                self.files[p] = change if isinstance(change, bytes) else dict(old, **change)
                with self.assertRaises(ValueError):
                    job.run('base', ROOT, 4, 'verify', 1)
                self.files[p] = old
        self.assertNotIn(FOLDER/'review.json', self.files)
        self.signed.assert_not_called()
        self.correct.assert_not_called()
