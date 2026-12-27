"""Synthetic receipts and mocked children for the #636–641 replay driver."""
from contextlib import redirect_stdout
from io import StringIO
import subprocess
import unittest
from unittest.mock import patch

from scripts.lc_evidence import dispatch_high_replay as replay


BASE = replay.ROOT.parent/'prior study'
OUT = replay.ROOT.parent/'private outputs'
ARGS = ['--base', str(BASE), '--root', str(OUT)]


def receipt():
    cases = [dict(pair=k, passed=k not in (4, 5, 7), limit=0.) for k in range(8)]
    del cases[5]['limit']  # numerical exception with no saved candidate
    return dict(summary=dict(id=636, attempts=8, passed=5), cases=cases)


def module(cmd):
    return cmd[cmd.index('-m')+1].split('.')[-1]


class HighReplay(unittest.TestCase):
    def test_original_results_do_not_require_projected_solver(self):
        with patch.object(replay.Path,'is_file',return_value=False):
            calls = [item for item in replay.commands(BASE,OUT,baseline=True) if item]
        self.assertNotIn('dispatch_terminal_run',[module(i) for i in calls])
        self.assertIn('--baseline',calls[-3])

    def test_default_dry_run_without_outputs(self):
        with patch.object(replay.subprocess, 'run') as run, patch.object(replay, 'preflight') as check, \
                patch.object(replay.Path, 'is_file', return_value=False), redirect_stdout(StringIO()) as log:
            replay.main(ARGS)
        run.assert_not_called()
        check.assert_not_called()
        text = log.getvalue()
        self.assertIn('high636.json', text)
        self.assertIn('dispatch_terminal_release', text)
        self.assertIn('dispatch_worker_bridge', text)
        self.assertIn('dispatch_demand_panel', text)
        self.assertNotIn('--publish', text)

    def test_private_command_order_and_late_selection(self):
        calls = []
        original = replay.read

        def read(path):
            if path.name == 'high636.json':
                self.assertEqual(len(calls), 15)
                self.assertEqual(module(calls[-1]), 'dispatch_high_release')
                return receipt()
            return original(path)

        def capture(cmd, *, cwd, env, check):
            self.assertTrue(check)
            self.assertEqual(cwd, replay.ROOT)
            self.assertTrue(all(env[k]=='1' for k in replay.THREADS))
            self.assertNotIn('--publish', cmd)
            calls.append(cmd)

        with patch.object(replay, 'preflight') as check, patch.object(replay, 'read', side_effect=read), \
                patch.object(replay.subprocess, 'run', side_effect=capture), redirect_stdout(StringIO()):
            replay.main(ARGS+['--execute'])
        check.assert_called_once_with(BASE, OUT)
        self.assertEqual([module(cmd) for cmd in calls],
                         ['dispatch_high']*14 + ['dispatch_high_release'] + ['dispatch_violation']*2
                         + ['dispatch_terminal_run']*3 + ['dispatch_terminal_release']*2 + [
                                                         'dispatch_worker_bridge', 'dispatch_demand_panel'])
        self.assertEqual([cmd[-6:] for cmd in calls[:14]],
                         [['--pair',str(k),'--action',a,'--workers','6']
                          for k in range(1,8) for a in ('run','verify')])
        self.assertEqual(calls[14][-4:], ['--base',str(BASE),'--private',str(OUT)])
        self.assertEqual([cmd[-2:] for cmd in calls[15:17]], [['--pair','4'], ['--pair','7']])
        self.assertEqual([cmd[-4:] for cmd in calls[17:20]],
                         [['--action',a,'--workers','6'] for a in ('preflight','run','verify')])
        for cmd in calls[-3:]:
            self.assertEqual(cmd[-4:], ['--private',str(OUT),'--base',str(BASE)])

    def test_require_both_five_step_arms_and_new_private_checks_before_launch(self):
        missing = [OUT/'runs613full/identity', OUT/'runs613full/both']
        for name in ('worker_bridge', 'demand_panel'):
            missing.extend([replay.Path(replay.__file__).with_name(f'dispatch_{name}.py'),
                            replay.VERIFY/f'lc_evidence_dispatch_{name}_20261228.json'])
        for absent in missing:
            def available(path):
                return path != absent
            with self.subTest(absent=absent), patch.object(replay.Path, 'is_dir', available), \
                    patch.object(replay.Path, 'is_file', available), patch.object(replay.subprocess,'run') as run:
                with self.assertRaises(ValueError):
                    replay.main(ARGS+['--execute'])
                run.assert_not_called()

    def test_receipt_order_and_first_rejection_gate(self):
        item = receipt()
        self.assertEqual(replay.saved_rejections(item), [4,7])
        item['cases'].reverse()
        with self.assertRaises(ValueError):
            replay.saved_rejections(item)
        item = receipt()
        item['cases'][1]['passed'] = False
        item['summary']['passed'] -= 1
        original = replay.read
        with patch.object(replay, 'preflight'), patch.object(replay, 'read', side_effect=lambda p:
                item if p.name=='high636.json' else original(p)):
            with self.assertRaisesRegex(ValueError, '#638'):
                list(replay.commands(BASE, OUT, execute=True))

    def test_invalid_destination_worker_and_nonzero_exit(self):
        for root in (BASE, BASE/'out', BASE.parent, replay.ROOT/'local'):
            with self.assertRaises(ValueError):
                list(replay.commands(BASE, root))
        for workers in (True, 0, 9):
            with self.assertRaises(ValueError):
                list(replay.commands(BASE, OUT, workers))
        error = subprocess.CalledProcessError(2, 'mock')
        with patch.object(replay, 'preflight'), redirect_stdout(StringIO()), \
                patch.object(replay.subprocess, 'run', side_effect=error) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                replay.main(ARGS+['--workers','2','--execute'])
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[0][-2:], ['--workers', '2'])
