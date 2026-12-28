"""#659. Synthetic accounting and in-memory receipts only. No forest solve."""
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_defer_solve as job
from tests.test_lc_dispatch_roll_root import case


ROOT = job.ROOT.parent/'synthetic659'
LANE = ROOT/'runs659/lane0'
FOLDER = LANE/'first'


def step(value, alpha=0., depth=2):
    return dict(alpha=alpha, raw=[value/2]*(depth+1), score=[value]*(depth+1),
                limit=value, merit=value)


def status(value):
    return {k: v for k, v in step(value).items() if k != 'alpha'}


class SolverTrace(unittest.TestCase):
    def test_complete_trace_and_registered_line_search(self):
        for depth in (2, 3):
            trace = [step(1., depth=depth)]
            trace.extend(step(2.**(-i), 2.**(-10), depth) for i in range(1, 19))
            job.check_trace(trace, depth)
            with self.assertRaises(ValueError):
                job.check_trace(trace+[step(2.**(-19), 1., depth)], depth)
        # A step is selected on merit. The largest scaled residual can rise.
        job.check_trace([step(1.), dict(step(1.1, .5), merit=.75)], 2)

    def test_bad_shapes_measures_and_steps(self):
        first = step(1.)
        for trace in ([], [step(1., .5)], [step(1., depth=3)], [dict(first, raw=[0., 0.])],
                      [dict(first, score=[1., np.nan, 1.])], [dict(first, raw=[0., 0., -.01])],
                      [dict(first, limit=.75)], [dict(first, merit=.25)], [dict(first, merit=1.5)],
                      [first, step(1., 1.)], [first, step(.5, .3)], [first, step(.5, 2.**-11)],
                      [step(1.e-10), step(0., 1.)]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                job.check_trace(trace, 2)

    def test_synthetic_zero_face_and_real_unsigned_candidate_rejection(self):
        with case('both', 2) as (t, x, v, _):
            x, v = x[:2], v[:2]
            t.adjust = 1.
            for _ in range(3):
                x.append(t.move(x[-1], t.allocation(x[-1], v[-1])).reshape(-1, 27))
                v.append(np.repeat(v[-1], 8, axis=0))
            p = job.model.Forest(t, x, v, 2)
            head = dict(parent=dict(layer=2), **job.origin(p, x, v, 2))
            self.assertLessEqual(head['nested'], 1.e-11)
            trial = dict(sha='candidate', trace=[dict(alpha=0., **head['first'])])
            with (patch.object(job, 'read', return_value=trial),
                  patch.object(job, 'digest', return_value='synthetic'),
                  patch.object(job, 'load', return_value=p.init(2, p.seed))):
                audit = job.inspect(p, FOLDER, head)
            self.assertFalse(audit['passed'])
            self.assertIn('raw', audit['failed'])
            self.assertEqual(audit['branches']['edges'], 18432)
            self.assertEqual(audit['counts']['terminal_nodes'], 16384)
            self.assertEqual(sum(audit['choice'].values()), 64)
            p.seed[0][0, 32] = .001
            with self.assertRaisesRegex(ValueError, 'Zero face'):
                job.origin(p, x, v, 2)


class ForestReceipt(unittest.TestCase):
    def setUp(self):
        self.files = {}
        self.enterContext(patch.object(job, 'read', side_effect=lambda p: deepcopy(self.files[p])))
        self.enterContext(patch.object(job, 'write_json', side_effect=self.write))
        self.enterContext(patch.object(job, 'digest', side_effect=self.digest))
        self.head = dict(id=659, parent=dict(layer=2), first=status(job.TOL))
        self.files[FOLDER/'registration.json'] = deepcopy(self.head)
        self.files[FOLDER/'tree.npz'] = b'synthetic'
        self.files[FOLDER/'trial.json'] = dict(sha=self.digest(FOLDER/'tree.npz'), trace=[step(job.TOL)])
        X = [np.zeros((64, 27)), np.zeros((512, 28)), np.zeros((4096, 27))]
        V = [np.zeros((64, 33)), np.zeros((512, 32)), np.zeros((4096, 32))]
        self.load = self.enterContext(patch.object(job, 'load', return_value=(X, V)))
        self.p = SimpleNamespace(start=X[0].copy(), lower=X[0].copy(), inner=object(),
                                 measure=lambda *_: status(job.TOL), allocation=self.allocation,
                                 m=SimpleNamespace(successors=lambda s, z: np.zeros((len(s), 16, 27))))
        self.branches = dict(roots=64, leaves=4096, parents=576)
        self.counts = dict(terminal_nodes=16384, nodes=18560)
        self.upper = dict(raw=job.TOL, transition=1.e-11)
        self.lower = dict(collateral=1.)
        self.strict = dict(collateral=.25)
        self.enterContext(patch.object(job.edges, 'audit',
                          new=lambda *_: (dict(self.upper), dict(self.lower), self.branches)))
        self.enterContext(patch.object(job.faces, 'audit',
                          new=lambda *_: (dict(raw=0.), dict(self.strict), self.counts)))
        self.deriv = self.enterContext(patch.object(job.derivative, 'audit',
                                      return_value=(np.ones(64), dict(defer_clock=1.e-11))))
        self.classify = self.enterContext(patch.object(job.derivative, 'faces',
                                         return_value=dict(lower=np.ones(64, dtype=bool))))

    @staticmethod
    def allocation(s, v):
        return {k: np.zeros(len(s)) for k in ('physical_delivery', 'ds', 'due', 'backlog', 'defer')}

    def digest(self, path):
        obj = self.files[path]
        data = obj if isinstance(obj, bytes) else json.dumps(obj, sort_keys=True).encode()
        return hashlib.sha256(data).hexdigest()

    def write(self, path, obj):
        self.assertNotIn(path, self.files)
        self.files[path] = deepcopy(obj)

    def inspect(self):
        return job.inspect(self.p, FOLDER, self.head)

    def test_closed_error_and_open_slack_faces(self):
        result = self.inspect()
        self.assertTrue(result['passed'])
        self.assertEqual(result['minima']['collateral'], .25)
        self.assertEqual(self.deriv.call_count, 2)
        self.assertIs(self.deriv.call_args_list[0].args[1], self.p.lower)
        for call in self.deriv.call_args_list:
            self.assertEqual(len(call.args[3]['due']), 16*64)
        self.upper['raw'] = np.nextafter(job.TOL, np.inf)
        self.strict['collateral'] = 0.
        self.deriv.return_value = np.ones(64), dict(defer_clock=np.nextafter(1.e-11, np.inf))
        result = self.inspect()
        self.assertFalse(result['passed'])
        self.assertEqual(set(result['failed']), {'raw', 'defer_clock'})
        self.assertEqual(result['bad'], dict(collateral=0.))

    def test_reject_partial_census_or_unpaired_option_faces(self):
        for k in self.counts:
            self.counts[k] -= 1
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, 'Complete boundary'):
                self.inspect()
            self.counts[k] += 1
        self.classify.side_effect = [dict(lower=np.ones(64)), dict(upper=np.ones(64))]
        with self.assertRaisesRegex(ValueError, 'Every option face'):
            self.inspect()

    def test_initial_state_end_measure_and_exclusive_outcomes(self):
        trial = self.files[FOLDER/'trial.json']
        for item in (dict(trace=trial['trace']), dict(trial, error='ArithmeticError'),
                     dict(trial, trace=[step(.5)])):
            self.files[FOLDER/'trial.json'] = item
            with self.assertRaisesRegex(ValueError, 'Exact starting point'):
                self.inspect()
        self.load.assert_not_called()
        self.files[FOLDER/'trial.json'] = trial
        self.p.start[0, 0] = .001
        with self.assertRaisesRegex(ValueError, 'Fixed surprise'):
            self.inspect()
        self.p.start[0, 0] = 0.
        self.p.measure = lambda *_: status(0.)
        with self.assertRaisesRegex(ValueError, 'Same saved residual'):
            self.inspect()

    def test_arithmetic_failure_kept_without_candidate(self):
        def fail(*_):
            self.p.trace.append(step(job.TOL))
            raise np.linalg.LinAlgError('x'*250)

        self.p.seed, self.p.correct = [], fail
        folder = LANE/'failed'
        self.files[folder/'registration.json'] = self.head
        with patch.object(job, 'save') as save:
            job.attempt(self.p, folder, 2)
            save.assert_not_called()
        trial = self.files[folder/'trial.json']
        self.assertNotIn('sha', trial)
        self.assertEqual(len(trial['detail']), 220)
        report = job.inspect(self.p, folder, self.head)
        self.assertFalse(report['passed'])
        self.assertEqual(report['error'], 'LinAlgError')
        self.load.assert_not_called()

    def test_signed_certificate_rejects_missing_or_changed_links(self):
        audit = self.inspect()
        self.files[FOLDER/'audit.json'] = audit
        self.files[FOLDER/'review.json'] = dict(edition='B', audit=self.digest(FOLDER/'audit.json'), passed=True)
        self.assertEqual(job.receipt(FOLDER, self.head), audit)
        for filename, change in (('registration.json', dict(id=658)), ('trial.json', dict(seconds=1.)),
                                 ('audit.json', dict(passed=False)), ('review.json', dict(edition='A')),
                                 ('review.json', dict(audit='copied')), ('review.json', dict(passed=False)),
                                 ('tree.npz', b'other')):
            path = FOLDER/filename
            saved = self.files[path]
            self.files[path] = change if isinstance(change, bytes) else dict(saved, **change)
            with self.subTest(file=filename), self.assertRaises(ValueError):
                job.receipt(FOLDER, self.head)
            self.files[path] = saved
        self.files = {p: obj for p, obj in self.files.items() if p.name != 'review.json'}
        with self.assertRaises(KeyError):
            job.receipt(FOLDER, self.head)

    def lane(self):
        self.files = {}
        days = [f'example{i:02d}' for i in range(22)]
        self.stream = [(d, 0, 2, object(), ([], []), dict(layer=2, day=d)) for d in days]

        def produce(problem, folder, depth):
            self.assertEqual(depth, 2)
            trial = dict(trace=[step(job.TOL)])
            if folder.name == days[4]:
                trial.update(error='ArithmeticError')
            else:
                self.write(folder/'tree.npz', folder.name.encode())
                trial.update(sha=self.digest(folder/'tree.npz'))
            self.write(folder/'trial.json', trial)

        self.enterContext(patch.object(Path, 'exists',
                          lambda p: p in self.files or any(f.parent == p for f in self.files)))
        self.enterContext(patch.object(job, 'private_directory', side_effect=lambda p: p))
        self.enterContext(patch.object(job, 'fingerprints', return_value=dict(code='frozen')))
        self.enterContext(patch.object(job.inputs.market, 'DATES', days))
        self.generate = self.enterContext(patch.object(job.inputs, 'generate', return_value=self.stream))
        self.enterContext(patch.object(job.model.model, 'installed', return_value=nullcontext()))
        self.enterContext(patch.object(job.model, 'Forest', return_value=self.p))
        self.enterContext(patch.object(job, 'origin', return_value=dict(first=self.head['first'], nested=0.)))
        self.attempt = self.enterContext(patch.object(job, 'attempt', side_effect=produce))
        self.enterContext(patch('builtins.print'))
        return days

    def test_lane_preserves_failure_and_b_seals_without_solving(self):
        days = self.lane()
        job.run('base', ROOT, 0, 'run')
        self.assertEqual(self.attempt.call_count, 22)
        self.assertNotIn(LANE/'review.json', self.files)
        job.run('base', ROOT, 0, 'verify')
        self.assertEqual(self.attempt.call_count, 22)
        self.assertEqual([a.args[3] for a in self.generate.call_args_list], ['A', 'B'])
        self.assertEqual(self.files[LANE/'index.json']['records'],
                         [self.digest(LANE/d/'audit.json') for d in days])
        self.assertFalse(self.files[LANE/days[4]/'review.json']['passed'])
        self.assertEqual(self.files[LANE/'review.json'],
                         dict(index=self.digest(LANE/'index.json'),
                              receipts=[self.digest(LANE/d/'review.json') for d in days]))
        self.files[LANE/'review.json']['receipts'][0] = self.digest(LANE/days[1]/'review.json')
        with self.assertRaisesRegex(ValueError, 'Signed lane'):
            job.run('base', ROOT, 0, 'verify')

    def test_no_index_for_incomplete_lane_or_wrong_calendar_order(self):
        self.lane()
        self.generate.return_value = self.stream[1:]
        with self.assertRaisesRegex(ValueError, 'target dates'):
            job.run('base', ROOT, 0, 'run')
        self.attempt.assert_not_called()
        self.generate.return_value = self.stream[:2]
        with self.assertRaisesRegex(ValueError, 'All 22'):
            job.run('base', ROOT, 0, 'run')
        self.assertNotIn(LANE/'index.json', self.files)
        self.assertNotIn(LANE/'review.json', self.files)
