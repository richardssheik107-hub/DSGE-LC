"""Small in-memory receipts for the no-solve #645 replay."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_uniform_interior as replay


def verdict(pair, projected):
    rows = []
    for sign in (2*pair+1, 2*pair):
        margins = [dict(month=j, n=8**j, min_debt=1., net=1., gross=1.,
                        over=0, binding=0, nonpositive=0, zero=0) for j in range(7)]
        row = dict(sign=sign, branches=replay.six.EDGES, fraction=1., passed=True,
                   maxima=dict(budget=0., resources=0., settlement=0., raw=0., scaled=0.),
                   minima=dict(collateral=1., strict=1., wealth=1.), limit=0.,
                   margins=margins, failed={}, bad={})
        if projected:
            row['worker_binding'] = 0
            row['maxima'].update(dict.fromkeys(replay.guard.leaf.WORKER_KEYS, 0.))
        rows.append(row)
    return rows


@contextmanager
def fixture(pair):
    root = Path('synthetic_private_645')
    t = SimpleNamespace(s=np.arange(27.), active=[])
    key = dict(day='synthetic', sign=2*pair+1, layer=1)
    folder = root/'runs636'/f'pair{pair}' if pair else root/'runs627/both/rank0'
    parent = root/'runs619/both/position2'
    stamp = {'code': 'test'}
    head = dict(id=636, pair=pair, arm='both', reference='receipt', five='d5', sha256_lf=stamp)
    summary = dict(mean=[.1]*4, min_shadow_slack=1.)
    trial = dict(sha='tree digest', trace=[dict(raw=[0.]*7, score=[0.]*7, limit=0., merit=0., alpha=0.)])
    files = {replay.REG: dict(id=645), folder/'trial.json': trial,
             folder/'kernel.json': dict(workers=2, counts=dict(workers=2, updates=0)),
             folder/'registration.json': dict(position=2),
             root/'roll_review.json': dict(sha256_lf=stamp, receipts={'long_both_2': 'prior'}),
             parent/'review.json': dict(edition='B', index='old', stage='root_rejected')}
    hashes = {folder/'review.json': 'receipt', parent/'review.json': 'prior', parent/'index.json': 'old'}
    audit = dict(passed=True, checks=verdict(pair, False), after=summary)
    checks = verdict(pair, True)
    tree = ([t.s.copy()[None]], [np.zeros((1, 32))])

    @contextmanager
    def install(tree, label='project'):
        tree.active.append(label)
        try:
            yield tree
        finally:
            tree.active.pop()

    def verify(context, x, v, target):
        if context.active != ['both', 'project'] or target != key or x is not tree[0] or v is not tree[1]:
            raise AssertionError('Must audit the original tree under both projected contexts')
        return checks

    with ExitStack() as stack:
        def mock(module, name, **kwargs):
            return stack.enter_context(patch.object(module, name, **kwargs))
        mock(replay, 'read', side_effect=files.__getitem__)
        mock(replay, 'write_json', side_effect=files.__setitem__)
        mock(replay, 'digest', side_effect=hashes.__getitem__)
        mock(replay, 'fingerprints', return_value=stamp)
        mock(Path, 'exists', side_effect=lambda: False)
        prepare = mock(replay.high, 'prepare', return_value=(t, key, None, head))
        signed = mock(replay.six, 'signed', return_value=audit)
        load = mock(replay.six, 'load', return_value=tree)
        mock(replay.six.d5.model, 'installed', side_effect=install)
        mock(replay.tp, 'terminal', side_effect=install)
        mock(replay.guard, 'verify', side_effect=verify)
        snapshot = mock(replay.six.d5, 'snapshot', return_value=summary)
        yield SimpleNamespace(run=lambda: replay.run(Path('base'), root, pair), root=root, files=files,
                              folder=folder, head=head, signed=signed, prepare=prepare, audit=audit,
                              load=load, checks=checks, snapshot=snapshot, active=t.active)


class InteriorReplay(unittest.TestCase):
    def test_original_and_rank_zero_use_distinct_receipts(self):
        for pair in (0, 3):
            with self.subTest(pair=pair), fixture(pair) as f:
                result = f.run()
                f.prepare.assert_called_once_with(Path('base'), f.root, pair, 'B')
                f.load.assert_called_once_with(f.folder/'tree.npz', 'tree digest')
                folder, header = f.signed.call_args.args
                self.assertEqual(folder, f.folder)
                self.assertEqual(header['id'], 636 if pair else 627)
                if not pair:
                    self.assertEqual((header['rank'], header['reference'], header['before']), (0, 'prior', 'd5'))
                self.assertEqual(result, f.files[f.root/f'interior645_{pair}.json'])
                self.assertEqual(result['receipt'], 'receipt')
                self.assertEqual(result['after'], f.audit['after'])
                self.assertEqual(result['checks'], f.checks)
                self.assertTrue(result['passed'])
                self.assertFalse(f.active)

    def test_rank_zero_prior_hash_required(self):
        with fixture(0) as f:
            f.files[f.root/'roll_review.json']['receipts']['long_both_2'] = 'wrong'
            with self.assertRaisesRegex(ValueError, 'continuation'):
                f.run()
            f.load.assert_not_called()

    def test_rejected_original_never_enters_projection(self):
        with fixture(4) as f:
            f.audit['passed'] = False
            with self.assertRaisesRegex(ValueError, 'accepted original'):
                f.run()
            f.load.assert_not_called()

    def test_one_failed_sign_has_no_snapshot(self):
        with fixture(2) as f:
            item = f.checks[1]
            item['maxima']['worker_cash'] = .01
            item.update(passed=False, failed={'worker_cash': .01})
            result = f.run()
            self.assertFalse(result['passed'])
            self.assertIsNone(result['after'])
            f.snapshot.assert_not_called()

    def test_incomplete_kernel_or_changed_snapshot_is_not_signed(self):
        with fixture(1) as f:
            f.checks[0]['branches'] -= 1
            with self.assertRaisesRegex(ValueError, 'Branch count'):
                f.run()
        with fixture(1) as f:
            f.snapshot.return_value = dict(mean=[0.]*4)
            with self.assertRaisesRegex(ValueError, 'Same tree'):
                f.run()
            self.assertFalse(f.active)
            self.assertNotIn(f.root/'interior645_1.json', f.files)
