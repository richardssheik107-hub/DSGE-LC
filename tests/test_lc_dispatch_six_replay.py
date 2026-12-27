"""Synthetic schedule and mocked process launches only."""
from contextlib import redirect_stdout
from io import StringIO
import subprocess
import sys
import unittest
from unittest.mock import patch

from scripts.lc_evidence import dispatch_six_replay as replay


BASE = replay.ROOT.parent/'prior inputs'
OUT = replay.ROOT.parent/'private outputs'
ARGS = ['--base', str(BASE), '--root', str(OUT)]


class Replay(unittest.TestCase):
    def test_all_stages_in_registered_order(self):
        jobs = replay.commands(BASE, OUT)
        self.assertEqual(len(jobs), 64)
        for start, module, field, n in ((0, 'six', '--rank', 7), (28, 'roll_six', '--child', 8)):
            actual = []
            for cmd in jobs[start:start+4*n]:
                self.assertEqual(cmd[0], sys.executable)
                self.assertEqual(cmd[cmd.index('-m')+1], 'scripts.lc_evidence.dispatch_'+module)
                actual.append(tuple(cmd[cmd.index(name)+1] for name in (field,'--arm','--action','--workers')))
            self.assertEqual(actual, [(str(i), arm, action, '6') for i in range(n)
                                      for arm in ('identity','both') for action in ('run','verify')])
        self.assertEqual(jobs[60][-2:], ['--action','summary'])
        self.assertEqual([cmd[cmd.index('-m')+1] for cmd in jobs[60:]],
                         ['scripts.lc_evidence.dispatch_'+m for m in
                          ('roll_six', 'delay', 'transfer', 'transfer_check')])
        self.assertEqual([cmd[-1] for cmd in jobs[61:]],
                         [str(OUT/f) for f in ('delay629.json','transfer630.json','lp630.json')])

    def test_default_prints_without_launch_or_private_inputs(self):
        with patch.object(replay.subprocess, 'run') as run, patch.object(replay, 'preflight') as check, \
                redirect_stdout(StringIO()) as stream:
            replay.main(ARGS)
        run.assert_not_called()
        check.assert_not_called()
        self.assertEqual(len(stream.getvalue().splitlines()), 64)

    def test_explicit_launch_stops_at_first_process_error(self):
        err = subprocess.CalledProcessError(3, 'mock')
        with patch.object(replay.subprocess, 'run', side_effect=[None, err]) as run, \
                patch.object(replay, 'preflight') as check, redirect_stdout(StringIO()):
            with self.assertRaises(subprocess.CalledProcessError):
                replay.main(ARGS + ['--workers','2','--execute'])
        check.assert_called_once_with(BASE, OUT)
        self.assertEqual(run.call_count, 2)
        for call, cmd in zip(run.call_args_list, replay.commands(BASE, OUT, 2)[:2], strict=True):
            self.assertEqual(call.args, (cmd,))
            self.assertTrue(call.kwargs['check'])
            self.assertEqual(call.kwargs['cwd'], replay.ROOT)
            self.assertTrue(all(call.kwargs['env'][k] == '1' for k in replay.THREADS))

    def test_refuse_overlapping_paths_and_invalid_workers(self):
        for dest in (BASE, BASE/'output', BASE.parent, replay.ROOT, replay.ROOT/'local'):
            with self.assertRaises(ValueError):
                replay.commands(BASE, dest)
        for workers in (0, 9, True):
            with self.assertRaises(ValueError):
                replay.commands(BASE, OUT, workers)
        with patch.object(replay.subprocess, 'run') as run, patch.object(replay.Path, 'is_dir', return_value=False):
            with self.assertRaises(ValueError):
                replay.main(ARGS + ['--execute'])
        run.assert_not_called()
