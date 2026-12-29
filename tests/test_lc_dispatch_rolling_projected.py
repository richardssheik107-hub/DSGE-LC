"""#721/722 portable tests. Tiny projected paths and in-memory checkpoint chains."""
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_rolling_projected as run, dispatch_rolling_review as review


def metric(value):
    return dict(raw=[0.]*5+[value, 0.], score=[value/2]*7, limit=value, merit=value)


def accepted(value):
    return [dict(alpha=1., edits=[0]*6, **metric(value))]


def signed_pair():
    keys = {'initial','state_replay','transition_plan','shock_all','raw'}
    keys.update(review.parent.solve.guard.terminal.leaf.WORKER_KEYS)
    return [dict(sign=sign, passed=True, branches=599184, fraction=1., limit=1.e-8,
                 maxima=dict.fromkeys(keys, 0.), minima={'strict':.1}, failed={}, bad={},
                 margins=[dict(month=j,n=8**j,nonpositive=0,over=0) for j in range(7)])
            for sign in (9,8)]


class Tiny(run.old.log.live_tree.Tree):
    """One representative per layer. No fitted transition or archive needed."""
    ns, nu, volume = 27, 32, 1.

    def __init__(self):
        self.m = SimpleNamespace(npositive=24, p=SimpleNamespace(beta=.99, gamma=[1.]*4))
        self.prob = np.ones(8)/8

    def init(self, depth, prior):
        return [np.zeros((1, self.ns)) for _ in range(depth+1)], prior

    def allocation(self, x, v):
        pair = v[:, 24:26]
        return dict(h=np.c_[pair, -pair.sum(1)])

    def move(self, x, z):
        child = x.copy()
        child[:, 0] = z['h'][:, 0]
        return child

    def measure(self, x, v):
        return metric(abs(float(v[0][0, 0])))


def path():
    tree = Tiny()
    x, v = tree.init(6, [np.zeros((1, tree.nu)) for _ in range(7)])
    v[0][0, 0] = 1.
    step = [(np.zeros_like(a), np.zeros((1, 32, 27))) for a in v]
    for g, h in step:
        g[0, 24] = 8.
        h[0, 24, 0] = 1.
    return tree, x, v, step


class NativeSearch(unittest.TestCase):
    def test_full_then_tie_then_first_strict_drop_and_projection_before_move(self):
        t, x, v, step = path()
        step[0][0][0, 0] = -4.
        X, V, final, rows = run.search(t, x, v, step, metric(1.))
        self.assertEqual([r['merit'] for r in rows], [3., 1., 0.])
        review.trial(rows, metric(1.), True)
        self.assertEqual(final, metric(0.))
        self.assertEqual(rows[-1]['edits'], [1]*6)
        self.assertEqual([a[0, 0] for a in X], [0.]+[1.]*6)
        self.assertEqual([a[0, 24] for a in V], [1.]*6+[3.])
        self.assertEqual(v[0][0, 0], 1.)
        self.assertTrue(all(a[0, 24] == 0. for a in v))

    def test_nonfinite_and_exceptions_are_rejections_without_replacing_input(self):
        t, x, v, step = path()
        before = metric(1.)
        with patch.object(t, 'measure', side_effect=[metric(np.nan), FloatingPointError(),
                          np.linalg.LinAlgError(), *[before]*8]):
            X, V, last, rows = run.search(t, x, v, step, before)
        self.assertIs(X, x)
        self.assertIs(V, v)
        self.assertIs(last, before)
        self.assertEqual([a['error'] for a in rows[:3]], ['ValueError', 'FloatingPointError', 'LinAlgError'])
        self.assertEqual(rows[-1]['alpha'], 2.**-10)
        review.trial(rows, before, False)
        with self.assertRaises(ValueError):
            review.trial(rows[:-1], before, False)

    def test_seven_layer_maxima_halvings_projection_counts_and_no_skipped_drop(self):
        for change in (dict(raw=[.3]*6), dict(raw=[-.1]*7), dict(score=[np.nan]*7),
                       dict(limit=.2), dict(merit=.2), dict(score=[.7]*7)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                review.metric({**metric(.3), **change})
        for change in (dict(alpha=.3), dict(edits=[2]+[0]*5), dict(edits=[False]*6),
                       dict(edits=[0]*5), dict(error='ValueError')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                review.trial([{**accepted(.5)[0], **change}], metric(1.), True)
        with self.assertRaises(ValueError):
            review.trial([*accepted(.8), dict(accepted(.5)[0], alpha=.5)], metric(1.), True)


class Checkpoints(unittest.TestCase):
    def setUp(self):
        self.tree, self.x, self.v, self.step = path()
        self.folder = Path('synthetic721')
        self.files = {}
        # Preserve production JSON, NPZ and digest code. No files on disk.
        @contextmanager
        def stream(p, mode='r', **kwargs):
            if 'x' in mode and p in self.files:
                raise FileExistsError(p)
            data = self.files[p] if 'r' in mode else b''
            with (io.BytesIO(data) if 'b' in mode else io.StringIO(data.decode())) as f:
                yield f
                if 'x' in mode:
                    self.files[p] = f.getvalue() if 'b' in mode else f.getvalue().encode()

        self.enterContext(patch.object(Path, 'open', stream))
        self.enterContext(patch.object(Path, 'mkdir'))
        self.enterContext(patch.object(Path, 'glob', lambda p, pat:
                          (q for q in self.files if q.parent == p and q.match(pat))))
        self.plan = dict(child=5, current=metric(1.), reused=[], source='synthetic')
        self.enterContext(patch.object(run, 'clock'))

    def start(self):
        p = self.folder/'start.json'
        run.write_json(p, self.plan)
        return run.digest(p)

    def resume(self):
        return run.resume(self.folder, self.tree, self.x, self.v, self.plan)

    def save(self, n, value, prev):
        controls = deepcopy(self.v)
        controls[0][0, 0] = value
        run.save(self.folder, n, controls, metric(value), accepted(value), prev)
        return run.digest(self.folder/f'step{n:02d}.json')

    def tiny_controls(self, p, sha):
        self.assertEqual(run.digest(p), sha)
        with np.load(io.BytesIO(self.files[p]), allow_pickle=False) as z:
            return [z[f'arr_{i}'] for i in range(7)]

    def test_reused_step_counts_once_latest_replayed_and_history_bound(self):
        self.plan.update(child=4, reused=[accepted(1.)])
        prev = self.start()
        self.assertEqual(self.resume()[3:], (prev, 1))
        second = self.save(2, .5, prev)
        third = self.save(3, .25, second)
        with patch.object(run, 'controls', self.tiny_controls):
            _, v, state, link, count = self.resume()
            self.assertEqual((v[0][0, 0], state, link, count), (.25, metric(.25), third, 3))
            with patch.object(self.tree, 'measure', return_value=metric(.26)), self.assertRaises(ValueError):
                self.resume()
        with self.assertRaises(FileExistsError):
            self.save(3, .25, second)
        self.files[self.folder/'step02.npz'] += b'changed'
        with self.assertRaisesRegex(ValueError, 'Ordered checkpoints'):
            self.resume()

    def test_wrong_parent_or_orphan_is_not_a_valid_restart(self):
        self.start()
        self.save(1, .5, 'wrong link')
        with self.assertRaisesRegex(ValueError, 'Ordered checkpoints'):
            self.resume()
        self.files[self.folder/'step02.npz'] = b'orphan'
        with self.assertRaisesRegex(ValueError, 'Paired checkpoints'):
            self.resume()

    def test_original_eighteen_step_budget_survives_restart(self):
        link = self.start()
        for n in range(1, 19):
            link = self.save(n, 2.**-n, link)
        with patch.object(run, 'controls', self.tiny_controls):
            self.assertEqual(self.resume()[-1], 18)
            self.save(19, 2.**-19, link)
            with self.assertRaisesRegex(ValueError, 'budget'):
                self.resume()

    def iterate(self, backward, parity=12):
        self.start()
        for obj, name, value in ((run, 'signature', self.plan['source']),
                                 (run.parallel, '_signature', None), (run.parallel, '_layout', None),
                                 (run.parallel, '_arena', nullcontext((None, {}, 0))),
                                 (run.parallel, '_single_thread', nullcontext()),
                                 (run.parallel, '_parity', parity)):
            self.enterContext(patch.object(obj, name, return_value=value))
        call = self.enterContext(patch.object(run.parallel.deep, 'backward', side_effect=backward))
        run.iterate(self.tree, self.folder, self.folder, self.x, self.v, self.plan, 1)
        self.assertIsInstance(call.call_args.args[1], run.old.log.SchurView)
        return run.read(self.folder/'end.json')

    def test_singular_direction_is_not_backtracking(self):
        end = self.iterate(np.linalg.LinAlgError('singular'))
        self.assertEqual((end['code'], end['detail'], end['count'], end['failed_trials']),
                         ('direction_error', 'LinAlgError', 0, []))

    def test_projection_alone_never_advances_the_solver(self):
        end = self.iterate([self.step])
        self.assertEqual((end['code'], end['count'], end['parity']), ('backtrack', 0, [12]))
        review.trial(end['failed_trials'], self.plan['current'], False)

    def test_incomplete_serial_parity_is_fatal(self):
        with self.assertRaisesRegex(ValueError, 'serial comparison'):
            self.iterate([self.step], parity=11)
        self.assertNotIn(self.folder/'end.json', self.files)

    def test_accepted_step_is_saved_before_internal_stop(self):
        self.step[0][0][0, 0] = -1.
        end = self.iterate([self.step])
        self.assertEqual((end['code'], end['count'], end['last']), ('internal', 1, metric(0.)))
        self.assertEqual(end['previous'], run.digest(self.folder/'step01.json'))

    def test_signed_child_uses_full_chain_and_reports_restart_gap(self):
        root = self.folder/'origin'
        self.folder = self.folder/'child5'
        initial = dict(child=dict(child=5), report=dict(converged=True), first=self.plan['current'])
        run.write_json(root/'runs670/child5/registration.json', dict(id=670, initial=initial, first=initial['first']))
        self.plan.update(id=721, opening=run.canonical(initial), start=run.canonical('seed'), first=initial['first'])
        previous = self.save(1, .5, self.start())
        end = dict(child=5, workers=1, previous=previous, count=1, parity=[], last=metric(.5),
                   code='direction_error', detail='LinAlgError', failed_trials=[])
        run.write_json(self.folder/'end.json', end)
        checks = signed_pair()
        for check in checks:
            check.update(passed=False, limit=.5, failed=dict(raw=.5))
            check['maxima']['raw'] = .5
        receipt = dict(last=run.digest(self.folder/'end.json'), edition='B', passed=False, checks=checks)
        run.write_json(self.folder/'review.json', receipt)
        args = root, self.folder.parent, 5, self.plan['source']
        summary, control = review.child(*args)
        self.assertIsNone(control)
        self.assertEqual(summary['failed'], ['raw'])
        self.assertEqual(summary['parity'], dict(recorded=0, expected=1, status='partial'))
        self.files[self.folder/'step02.json'] = b'unlinked'
        with self.assertRaisesRegex(ValueError, 'paired checkpoints'):
            review.child(*args)


class SignedReview(unittest.TestCase):
    def setUp(self):
        # Keep public #670 and #719 reference numbers, skipping only repeated
        # repository fingerprint scans while probing individual predicates.
        self.enterContext(patch.object(review.parent, 'verify'))
        self.enterContext(patch.object(run.feasible, 'verify'))
        self.enterContext(patch.object(review, 'signature', return_value='a'*64))
        first = run.read(run.feasible.PUBLIC)
        previous = run.read(review.parent.PUBLIC)['children']
        rows = []
        for k in range(4, 8):
            start = previous[k]['maximum'] if k < 6 else 1.
            rows.append(dict(child=k, passed=True, stop='internal', error='', start=start,
                             steps=1, alphas=[1.], limits=[1.e-10], final=1.e-10, peak=5,
                             failed=[], edges=1198368, controls=run.canonical(k),
                             parity=dict(recorded=1, expected=1, status='complete')))
        step = first['attempts'][-1]
        rows[0].update(steps=2, alphas=[step['alpha'], 1.], limits=[step['limit'], 1.e-10])
        self.body = dict(id=722, source=review.signature(), passed=8, updated=rows,
                         parent=dict(stage='consistent', passed=2, raw=1.e-8, scaled=1.e-8))

    def test_two_signs_are_mandatory_even_after_eight_children(self):
        self.assertEqual(review.verify(self.body), run.canonical(self.body))
        for parent in (None, dict(self.body['parent'], passed=1), dict(self.body['parent'], scaled=1.01e-8),
                       dict(self.body['parent'], raw=-1.), dict(self.body['parent'], scaled=np.nan),
                       dict(self.body['parent'], other=[1])):
            with self.subTest(parent=parent), self.assertRaises(ValueError):
                review.verify(dict(self.body, parent=parent))
        rejected = dict(stage='root_rejected', passed=1, raw=.25, scaled=.3)
        review.verify(dict(self.body, parent=rejected))

    def test_signed_failure_blocks_parent_even_at_internal_limit(self):
        self.body['updated'][-1].update(passed=False, failed=['budget'])
        self.body['passed'] = 7
        with self.assertRaises(ValueError):
            review.verify(self.body)
        self.body['parent'] = None
        review.verify(self.body)
        with patch.object(review, 'child', side_effect=[(a, None) for a in self.body['updated']]), \
             patch.object(review.parent.src, 'prepare', side_effect=AssertionError('No parent at 7/8')), \
             patch.object(run, 'signature', return_value='b'*64):
            self.assertEqual(review.project(None, None, None), self.body)

    def test_backtrack_can_meet_original_tolerance_while_missing_internal_target(self):
        row = self.body['updated'][-1]
        row.update(stop='backtrack', limits=[1.e-8], final=1.e-8, parity=review.parity(7,1,'backtrack',2))
        review.verify(self.body)
        for change in (dict(stop='iterations'), dict(stop='internal'), dict(stop='direction_error'),
                       dict(edges=599184), dict(alphas=[.3]), dict(failed=['stock']),
                       dict(limits=[1.01e-8], final=1.01e-8), dict(peak=7)):
            candidate = deepcopy(self.body)
            candidate['updated'][-1].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                review.verify(candidate)

    def test_719_step_and_release_schema_cannot_be_replaced(self):
        for change in (dict(alphas=[.25, 1.]), dict(start=1.), dict(limits=[.3, 1.e-10]),
                       dict(controls='not a digest'), dict(arrays=[1.]), dict(edges=True)):
            candidate = deepcopy(self.body)
            candidate['updated'][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                review.verify(candidate)
        with self.assertRaises(ValueError):
            review.verify(dict(self.body, extra=[1.]))

    def test_resumed_parity_is_reported_separately_from_numeric_acceptance(self):
        row = self.body['updated'][0]
        row['parity'] = review.parity(4, 2, 'internal', 0)
        self.assertEqual(row['parity'], dict(recorded=0, expected=1, status='partial'))
        review.verify(self.body)
        row['parity']['status'] = 'complete'
        with self.assertRaises(ValueError):
            review.verify(self.body)
        self.assertEqual(review.parity(4, 1, 'direction_error', 0)['status'], 'no_direction')
        self.assertEqual(review.parity(5, 1, 'backtrack', 1)['status'], 'partial')
        for args in ((5, 0, 'backtrack', 0), (4, 1, 'internal', 1), (5, 1, 'internal', True)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                review.parity(*args)

    def test_independent_signs_reject_hidden_terminal_debt_or_residual_failure(self):
        checks = signed_pair()
        self.assertTrue(review.signed(checks))
        with self.assertRaises(ValueError):
            review.signed(checks[::-1])
        checks[1]['margins'][-1]['over'] = 1
        with self.assertRaises(ValueError):
            review.signed(checks)
        checks[1]['passed'] = False
        self.assertFalse(review.signed(checks))
        checks[1]['maxima']['raw'] = .5
        with self.assertRaises(ValueError):
            review.signed(checks)
        checks[1]['failed']['raw'] = .5
        self.assertFalse(review.signed(checks))
