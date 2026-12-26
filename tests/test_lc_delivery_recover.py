"""Lightweight checks of #495 receipt validation and staged recovery."""
import copy
import json
from pathlib import Path
from tempfile import gettempdir
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from scripts.lc_evidence import delivery_recover as recovery


ARCHIVE = Path(gettempdir()).resolve() / 'test-closure-recovery'
DESIGN = recovery.sol.b.group(ARCHIVE, 1, 'free', recovery.sol.H)
STAGING = DESIGN.with_name(DESIGN.name + '.recovery')
MONTH = '2025-01'


def checked(cause='accepted'):
    scan = dict(branches=256, failed={}, bad={}, raw=0., scaled=0., initial=0., minimum=1.)
    margins = [dict(month=j, n=n, nonpositive=0, over=0) for j, n in enumerate((16, 128))]
    prior = dict(plan_outside=0, plan=0., all_owners=0., kkt=0.)
    check = dict(scan=scan, limit=0., metrics=dict(limit=0.), margins=margins,
                 prior=prior, dynamic=True, price_plan=True, passed=cause == 'accepted')
    if cause == 'prior_condition':
        prior['all_owners'] = 1.
        check['price_plan'] = False
    elif cause == 'future_condition':
        scan['failed']['raw'] = 1.
        check['dynamic'] = False
    elif cause == 'verification_failed':
        check['metrics']['limit'] = 1.
    return dict(cause=cause, check=check, passed=check['passed'])


class DeliveryRecovery(unittest.TestCase):
    def test_layer_shapes_widths_and_finiteness(self):
        x = [np.zeros((8, 27)), np.zeros((64, 27))]
        v = [np.zeros((8, 32)), np.zeros((64, 32))]
        with patch.object(recovery.sol, 'H', 1):
            self.assertEqual(recovery.check_layers(x, v), [16, 128])
            for bad in (v[:1], [v[0], v[1].T], [v[0], v[1].astype('float32')],
                        [v[0], v[1] + np.inf]):
                with self.assertRaises(ValueError):
                    recovery.check_layers(x, bad)

    def test_rejects_wrong_cause_branch_count_or_layer_count(self):
        for cause in ('accepted', 'prior_condition', 'future_condition', 'verification_failed'):
            recovery.check_outcome(checked(cause), [16, 128])
        original = checked('prior_condition')
        wrong_cause = dict(original, cause='future_condition')
        wrong_count = copy.deepcopy(original)
        wrong_count['check']['scan']['branches'] = 255
        wrong_layer = copy.deepcopy(original)
        wrong_layer['check']['margins'][1]['n'] = 127
        for note in (wrong_cause, wrong_count, wrong_layer):
            with self.assertRaises(ValueError):
                recovery.check_outcome(note, [16, 128])

    def test_unscanned_witness_must_reproduce_original_error(self):
        note = dict(cause='verification_failed', error='ArithmeticError', info='same failure')
        npz = MagicMock()
        npz.__enter__.return_value.files = ['x0', 'x1', 'v0', 'v1']
        with (
            patch.object(recovery.sol, 'H', 1),
            patch.object(recovery.sol, 'frozen', return_value=(note, object(), object())),
            patch.object(recovery, 'check_layers', return_value=[16, 128]),
            patch.object(recovery.np, 'load', return_value=npz),
            patch.object(recovery.sol, 'rescan', side_effect=ArithmeticError('same failure')) as scan,
        ):
            args = (None, DESIGN / MONTH, MONTH, {'amount': 1.}, None, {})
            recovery.validate_trial(*args)
            scan.side_effect = ArithmeticError('different failure')
            with self.assertRaisesRegex(ValueError, 'Same original verification exception'):
                recovery.validate_trial(*args)
            scan.side_effect = None
            with self.assertRaisesRegex(ValueError, 'could not be reproduced'):
                recovery.validate_trial(*args)

    def test_parseable_receipt_belongs_to_validator_and_truncated_receipt_is_recoverable(self):
        file = DESIGN / MONTH / 'audit.json'
        with (
            patch.object(Path, 'exists', return_value=True),
            patch.object(Path, 'is_file', return_value=True),
            patch.object(recovery, 'read', return_value={}) as read,
        ):
            self.assertTrue(recovery.receipt(file))
            read.side_effect = json.JSONDecodeError('truncated', '{', 1)
            self.assertFalse(recovery.receipt(file))
            read.side_effect = OSError('directory permission')
            with self.assertRaises(OSError):
                recovery.receipt(file)

    def test_inactive_stage_reused_and_checked_before_install(self):
        stages = STAGING / 'staged' / MONTH
        orphan = stages / 'a'
        damaged = stages / 'b'
        staged = stages / 'c'
        order = []

        def receipt(path):
            return path in (damaged / 'audit.json', staged / 'audit.json')

        def validate(t, folder, *args):
            if folder == damaged:
                order.append('preserve damaged')
                raise ValueError('invalid staged evidence')
            self.assertEqual(folder, staged)
            order.append('validate')

        def install(source, target, *args):
            self.assertEqual((source, target), (staged, DESIGN / MONTH))
            order.append('install')

        with (
            patch.object(Path, 'mkdir'),
            patch.object(Path, 'iterdir', return_value=iter([orphan, damaged, staged])),
            patch.object(Path, 'is_dir', return_value=True),
            patch.object(recovery, 'receipt', side_effect=receipt),
            patch.object(recovery, 'validate_trial', side_effect=validate),
            patch.object(recovery, 'install', side_effect=install),
            patch.object(recovery.sol, 'one') as one,
            patch('builtins.print'),
        ):
            self.assertTrue(recovery.recover_month(None, MONTH, {}, None, {},
                                                   DESIGN, STAGING, ARCHIVE, False))
            one.assert_not_called()
        self.assertEqual(order, ['preserve damaged', 'validate', 'install'])

    def test_fresh_failed_validation_leaves_stage_and_target_untouched(self):
        with (
            patch.object(Path, 'mkdir'),
            patch.object(Path, 'iterdir', return_value=iter([])),
            patch.object(recovery, 'receipt', return_value=False),
            patch.object(recovery.sol, 'one') as one,
            patch.object(recovery, 'validate_trial', side_effect=ValueError('evidence')),
            patch.object(recovery, 'install') as install,
            patch.object(recovery, 'uuid4', return_value=SimpleNamespace(hex='new-trial')),
        ):
            with self.assertRaisesRegex(ValueError, 'evidence'):
                recovery.recover_month(None, MONTH, {}, None, {}, DESIGN, STAGING, ARCHIVE, False)
            self.assertEqual(one.call_args.args[1], STAGING / 'staged' / MONTH / 'new-trial')
            install.assert_not_called()

    def test_install_preserves_interruption_without_overwriting_a_complete_month(self):
        target = DESIGN / MONTH
        staged = STAGING / 'staged' / MONTH / 'valid'
        order = []
        with (
            patch.object(Path, 'exists', return_value=True),
            patch.object(Path, 'is_dir', return_value=True),
            patch.object(Path, 'is_file', return_value=True),
            patch.object(Path, 'mkdir'),
            patch.object(recovery, 'receipt', return_value=False) as receipt,
            patch.object(recovery, 'sync', side_effect=lambda f: order.append(('sync', f.name))),
            patch.object(recovery, 'preserve', side_effect=lambda *a: order.append(('preserve', a[0]))),
            patch.object(recovery, 'move', side_effect=lambda *a: order.append(('install', a[1]))),
        ):
            recovery.install(staged, target, STAGING, ARCHIVE)
            self.assertEqual(order, [('sync', 'audit.json'), ('sync', 'solution.npz'),
                                     ('preserve', target), ('install', target)])
            order.clear()
            receipt.return_value = True
            with self.assertRaisesRegex(ValueError, 'completed month'):
                recovery.install(staged, target, STAGING, ARCHIVE)
            self.assertEqual(order, [('sync', 'audit.json'), ('sync', 'solution.npz')])

    def test_check_mode_calls_frozen_stream_reader(self):
        with (
            patch.object(recovery.sol, 'inputs', return_value=(None, {MONTH: {}}, None, [], {})),
            patch.object(recovery.sol, 'seed', return_value=None),
            patch.object(recovery, 'recover_month', return_value=False) as month,
            patch.object(recovery, 'receipt', return_value=True),
            patch.object(recovery.sol, 'stream', return_value=iter([])) as stream,
        ):
            result = recovery.run(None, None, ARCHIVE, 1, 'free', check_only=True)
        self.assertEqual(result, dict(months=1, installed=0, index_action='read'))
        self.assertTrue(month.call_args.args[-1])
        self.assertEqual(stream.call_args.args[-1], 'read')

    def test_sealed_index_never_authorizes_fresh_month_replacement(self):
        index = DESIGN / 'index.json'
        with (
            patch.object(recovery.sol, 'inputs', return_value=(None, {MONTH: {}}, None, [], {})),
            patch.object(recovery.sol, 'seed', return_value=None),
            patch.object(recovery, 'receipt', side_effect=lambda p: p == index),
            patch.object(recovery.sol, 'one') as one,
            patch.object(recovery.sol, 'stream') as stream,
        ):
            with self.assertRaisesRegex(ValueError, 'no complete receipt'):
                recovery.run(None, None, ARCHIVE, 1, 'free')
            one.assert_not_called()
            stream.assert_not_called()

    def test_recovery_delegates_missing_index_to_original_resume_logic(self):
        with (
            patch.object(recovery.sol, 'inputs', return_value=(None, {MONTH: {}}, None, [], {})),
            patch.object(recovery.sol, 'seed', return_value=None),
            patch.object(recovery, 'recover_month', return_value=True),
            patch.object(recovery, 'receipt', return_value=False),
            patch.object(Path, 'exists', return_value=True),
            patch.object(recovery, 'preserve') as preserve,
            patch.object(recovery, 'sync') as sync,
            patch.object(recovery.sol, 'stream', return_value=iter([])) as stream,
        ):
            result = recovery.run(None, None, ARCHIVE, 1, 'free')
        self.assertEqual(result, dict(months=1, installed=1, index_action='resume'))
        self.assertEqual(stream.call_args.args[-1], 'resume')
        preserve.assert_called_once_with(DESIGN / 'index.json', STAGING, ARCHIVE)
        sync.assert_called_once_with(DESIGN / 'index.json')


if __name__ == '__main__':
    unittest.main()
