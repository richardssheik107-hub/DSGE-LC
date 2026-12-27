"""Synthetic comparisons and CLI checks without touching private archives."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import math
import unittest
from unittest.mock import patch

from scripts.lc_evidence import dispatch_cold as cold


RULE = cold.release.RULES[0]


def published():
    return dict(id=625, guards={rule:dict(both_half=dict(reused=4, accepted=12, inherited=2),
                                         quarter=dict(reused=0)) for rule in cold.release.RULES},
                rolling=dict(consistent=False, peak=[1.e-8, 0.]))


def fresh(base):
    result = deepcopy(base)
    for rule in cold.release.RULES:
        result['guards'][rule]['both_half']['reused'] = 0
    return result


class ColdComparisonTest(unittest.TestCase):
    def test_only_zero_both_half_reuse_is_allowed(self):
        public = published()
        replay = fresh(public)
        self.assertEqual(cold.differences(public, replay), [])
        self.assertEqual(public['guards'][RULE]['both_half']['reused'], 4)
        expected = f'guards.{RULE}.both_half.reused'
        for value in (False, 0., -1, 4, None):
            with self.subTest(value=value):
                replay['guards'][RULE]['both_half']['reused'] = value
                self.assertEqual(cold.differences(public, replay), [expected])
        del replay['guards'][RULE]['both_half']['reused']
        self.assertEqual(cold.differences(public, replay), [expected])

    def test_other_reuse_and_guard_outcomes_are_exact(self):
        public = published()
        replay = fresh(public)
        replay['guards'][RULE]['quarter']['reused'] = 1
        replay['guards'][RULE]['both_half']['inherited'] -= 1
        self.assertEqual(cold.differences(public, replay),
                         [f'guards.{RULE}.both_half.inherited', f'guards.{RULE}.quarter.reused'])

    def test_continuous_and_discrete_differences_are_exact_and_typed(self):
        public = published()
        replay = fresh(public)
        replay['rolling']['peak'] = [math.nextafter(1.e-8, 0.), -0.]
        replay['rolling']['consistent'] = 0
        self.assertEqual(cold.differences(public, replay),
                         ['rolling.consistent', 'rolling.peak[0]', 'rolling.peak[1]'])

    def test_unknown_keys_and_values_are_not_echoed(self):
        public = published()
        replay = fresh(public)
        replay['rolling']['private-key'] = 'private-value'
        replay['rolling']['peak'].append('private-list')
        self.assertEqual(cold.differences(public, replay),
                         ['rolling.peak.<unexpected-item>', 'rolling.<unexpected-field>'])
        replay['rolling']['peak'] = [1.e-8]
        self.assertEqual(cold.differences(public, replay), ['rolling.peak[1]', 'rolling.<unexpected-field>'])

    def cli(self, replay=None, fail=None):
        public = published()
        root = cold.release.ROOT.parent
        stdout, stderr = StringIO(), StringIO()
        with patch('sys.argv', ['dispatch_cold', '--private', str(root)]), patch.object(
            cold.release, 'read', return_value=public
        ), patch.object(cold.release, 'project', return_value=replay, side_effect=fail) as project, patch.object(
            cold.release, 'verify'
        ) as verify, redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                cold.main()
                code = 0
            except SystemExit as exc:
                code = exc.code
        project.assert_called_once_with(root)
        return code, stdout.getvalue(), stderr.getvalue(), verify.call_count

    def test_cli_accepts_and_validates_both_receipts(self):
        code, out, err, checked = self.cli(fresh(published()))
        self.assertEqual((code, err, checked), (0, '', 2))
        self.assertIn('matches', out)

    def test_cli_mismatch_fails_without_echoing_values(self):
        replay = fresh(published())
        replay['rolling']['peak'][0] = 'private-value'
        code, out, err, checked = self.cli(replay)
        self.assertEqual((code, out, checked), (1, '', 1))
        self.assertIn('rolling.peak[0]', err)
        self.assertNotIn('private-value', err)

    def test_cli_suppresses_private_projection_errors(self):
        code, out, err, checked = self.cli(fail=ValueError('private-file and private-value'))
        self.assertEqual((code, out, checked), (1, '', 1))
        self.assertIn('projection failed', err)
        self.assertNotIn('private', err)


if __name__ == '__main__':
    unittest.main()
