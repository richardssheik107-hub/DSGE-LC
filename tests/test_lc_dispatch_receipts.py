"""Synthetic receipt, exception and no-escape checks. No archived decision arrays."""

from copy import deepcopy
from pathlib import Path
from stat import S_IFREG, FILE_ATTRIBUTE_REPARSE_POINT
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.lc_evidence import dispatch_receipts as r


SHA = 'a'*64
OTHER = 'b'*64
ROOT = Path('dummy-archive').resolve()
ARM = 'pickup'
RULE = 'i1_near'
STAMP = {'scripts/example.py': SHA}


def trace(limit=1.e-9):
    return [dict(alpha=0., raw=[limit]*5, score=[limit]*5, limit=limit, merit=limit)]


def error(detail, label='FloatingPointError'):
    return dict(label='direct', seconds=1., error=label, detail=detail, trace=trace())


def attempt(passed=True):
    checks = [dict(sign=k, branches=9360, fraction=1., limit=1.e-9, passed=passed) for k in (1,0)]
    step = dict(label='direct', seconds=1., trace=trace(), checks=checks, sha=OTHER,
                blocks=dict(blocks=0, checked=0, parents=0))
    return dict(arm=ARM, source=OTHER, passed=passed, steps=[step])


class DispatchReceiptsTests(unittest.TestCase):
    def test_exact_pair_artifact_and_source(self):
        meta = dict(sha=SHA, pair=0, passed=True)
        with patch.object(r, '_receipt', return_value=(attempt(), SHA)), patch.object(r, '_members') as roster:
            with patch.object(r, '_payload', return_value=(None, OTHER)):
                self.assertEqual(r._attempt(ROOT, ARM, meta, OTHER), (SHA, 0))
                roster.assert_called_once_with(ROOT, files=['audit.json', 'direct.npz'])
                with self.assertRaisesRegex(ValueError, 'source'):
                    r._attempt(ROOT, ARM, meta, SHA)
            with patch.object(r, '_payload', return_value=(None, SHA)):
                with self.assertRaisesRegex(ValueError, 'Candidate bytes'):
                    r._attempt(ROOT, ARM, meta, OTHER)

    def test_only_recognized_numeric_errors_with_initialized_legal_trace(self):
        r._error(error('overflow encountered in exp'))
        r._error(error('Singular matrix', 'LinAlgError'))
        for message, label, issue in (
            ('Survey cover cannot fund the opening batch', 'ValueError', 'Opening feasibility'),
            ('Mismatch on scaled leaf update or derivative', 'ValueError', 'Acceleration kernel'),
            ('No idea what happened', 'AssertionError', 'Unclassified'),
        ):
            with self.assertRaisesRegex(ValueError, issue):
                r._error(error(message, label))
        bad = error('overflow encountered in exp')
        bad['trace'] = []
        with self.assertRaisesRegex(ValueError, 'initialized'):
            r._error(bad)
        bad['trace'] = [dict(trace()[0], alpha=.5)]
        with self.assertRaisesRegex(ValueError, 'initialized'):
            r._error(bad)

    def test_candidate_and_failed_intermediate_keep_original_labels(self):
        info = dict(sha=SHA, pair=0, passed=False)
        row = attempt(False)
        row['steps'] = [error('overflow encountered in exp'), dict(
            error('Singular matrix', 'LinAlgError'), label='half',
        )]
        with patch.object(r, '_receipt', return_value=(row, SHA)), patch.object(r, '_members') as members:
            self.assertEqual(r._attempt(ROOT, ARM, info), (SHA, 2))
            members.assert_called_once_with(ROOT, files=['audit.json'])
        bad = deepcopy(row)
        bad['steps'][1]['label'] = 'retry'
        with patch.object(r, '_receipt', return_value=(bad, SHA)):
            with self.assertRaisesRegex(ValueError, 'step label'):
                r._attempt(ROOT, ARM, info)

    def test_reparse_and_hardlink_objects_refused(self):
        with patch.object(Path, 'lstat', return_value=SimpleNamespace(
            st_mode=S_IFREG, st_file_attributes=FILE_ATTRIBUTE_REPARSE_POINT, st_nlink=1,
        )):
            with self.assertRaisesRegex(ValueError, 'reparse'):
                r._path(ROOT, folder=False)
        with patch.object(Path, 'lstat', return_value=SimpleNamespace(
            st_mode=S_IFREG, st_file_attributes=0, st_nlink=2,
        )):
            with self.assertRaisesRegex(ValueError, 'hard link'):
                r._path(ROOT, folder=False)

    def test_lane_requires_exact_roster_and_receipt_binding(self):
        receipts = [dict(index=SHA, review=OTHER)]*4
        roster = r.solve.lag.pairs(0)
        header = dict(id=607, arm=ARM, rule=RULE, lane=0, origin=receipts, sha256_lf=STAMP)
        entries = [dict(day=d, pair=k, passed=True, sha=SHA) for d,k in roster]
        note = dict(index=SHA, edition='B', passed=44)
        with patch.object(r, '_path'), patch.object(r, '_members'), patch.object(r, '_attempt', return_value=(SHA,0)):
            with patch.object(r, '_receipt', side_effect=[(header,SHA),(dict(header,entries=entries),SHA),(note,SHA)]):
                audits, info = r._lane(ROOT, ARM, RULE, 0, receipts, STAMP)
                self.assertEqual(list(audits), roster)
                self.assertEqual(info['passed'], 44)
            wrong = list(reversed(entries))
            with patch.object(r, '_receipt', side_effect=[(header,SHA),(dict(header,entries=wrong),SHA),(note,SHA)]):
                with self.assertRaisesRegex(ValueError, 'roster'):
                    r._lane(ROOT, ARM, RULE, 0, receipts, STAMP)
            with patch.object(r, '_receipt', side_effect=[
                (header,SHA), (dict(header,entries=entries),SHA), (dict(note, index=OTHER),SHA),
            ]):
                with self.assertRaisesRegex(ValueError, 'B review'):
                    r._lane(ROOT, ARM, RULE, 0, receipts, STAMP)

    def test_full_census_does_not_skip_a_rule_or_lane(self):
        sources = {key: SHA for lane in range(4) for key in r.solve.lag.pairs(lane)}
        def simulated(dest, arm, rule, lane_id, *args):
            result = dict.fromkeys(r.solve.lag.pairs(lane_id), SHA)
            return result, dict(passed=44, recorded_numerical_exceptions=0)
        with patch.object(r, '_root', side_effect=lambda p: p), patch.object(r, '_members'), patch.object(
            r, '_origin', return_value=([], sources)
        ), patch.object(r, 'fingerprints', return_value=STAMP), patch.object(r, '_lane', side_effect=simulated) as audit:
            result = r.collect(ROOT, ROOT.with_name('separate-origin'))
        self.assertEqual(audit.call_count, 80)
        self.assertEqual((result['lanes'], result['attempts']), (80, 3520))
        self.assertTrue(all(report['complete_window'] for arm in result['groups'].values() for report in arm.values()))


if __name__ == '__main__':
    unittest.main()
