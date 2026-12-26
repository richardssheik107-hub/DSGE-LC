"""Portable receipt and pairing tests for the private comparison checkpoint."""
import copy
from pathlib import Path
from tempfile import gettempdir
import unittest
from unittest.mock import patch

from scripts.lc_evidence import delivery_checkpoint as checkpoint
from scripts.lc_evidence import record


PRIVATE = Path(gettempdir()).resolve() / 'checkpoint-test-input'
OUTPUT = PRIVATE / 'comparison'


def opening(date, delay):
    year, month = map(int, date.split('-'))
    year, month = divmod(12 * year + month - 1 - 2 - delay, 12)
    return f'{year:04}-{month + 1:02}'


def status_table():
    rows = []
    scores = {}
    for rule, design in enumerate(checkpoint.r.keys()):
        policy = checkpoint.sup.REPORT.tag(*design, 4)
        section_scores = {}
        for section, source in checkpoint.sup.REPORT.SOURCES.items():
            counts = dict(expected=len(source.DATES), neutral=0, candidate=0, paired=0)
            for j, date in enumerate(source.DATES):
                layer = int(date == checkpoint.news.DELAYED)
                neutral = j != rule
                candidate = j >= rule
                paired = neutral and candidate
                missing = 0 if candidate else 8 ** (layer + 1)
                parents, expanded = checkpoint.news.shape(date, True)
                values = dict(policy=policy, date=date, section=section, layer=layer,
                              opening_month=opening(date, layer), neutral=neutral,
                              candidate=candidate, paired=paired, expected_compressed=8 * parents,
                              missing_compressed=missing, missing_expanded=expanded * missing)
                rows.append({key: str(value) for key, value in values.items()})
                for key in ('neutral', 'candidate', 'paired'):
                    counts[key] += int(values[key])
            section_scores[section] = counts
        scores[policy] = section_scores
    return rows, scores


class DeliveryCheckpoint(unittest.TestCase):
    def test_each_family_binds_its_own_certificate(self):
        signed = checkpoint.paths(489)
        closed = checkpoint.paths(495)
        self.assertIn(checkpoint.a.OUT, signed)
        self.assertIn(checkpoint.op.OUT, signed)
        self.assertNotIn(checkpoint.c.OUT, signed)
        self.assertEqual(closed, [*signed, checkpoint.c.OUT])
        with self.assertRaises(ValueError):
            checkpoint.paths(494)

    def test_pair_rejects_swapped_version_cross_family_and_changed_audit(self):
        task = 'support'
        directories = tuple(PRIVATE / (task + version) for version in 'AB')
        proofs = {d / 'binding.json': dict(family=489, version=version, task=task, audit=version)
                  for d, version in zip(directories, 'AB', strict=True)}
        file_hashes = {d / 'audit.json': version for d, version in zip(directories, 'AB', strict=True)}
        with (
            patch.object(checkpoint, 'read', side_effect=proofs.__getitem__),
            patch.object(checkpoint, 'digest', side_effect=file_hashes.__getitem__),
            patch.object(checkpoint, 'check_hashes') as hashes,
        ):
            self.assertEqual(checkpoint.pair(PRIVATE, task, 489), directories)
            self.assertEqual(hashes.call_args.args[1], checkpoint.paths(489))
            proof = proofs[directories[1] / 'binding.json']
            for key, changed in (('version', 'A'), ('family', 495), ('task', 'score'), ('audit', 'stale')):
                with self.subTest(field=key):
                    old = proof[key]
                    proof[key] = changed
                    with self.assertRaises(ValueError):
                        checkpoint.pair(PRIVATE, task, 489)
                    proof[key] = old
            del file_hashes[directories[1] / 'audit.json']
            with patch.object(checkpoint, 'digest', side_effect=FileNotFoundError('audit.json')):
                with self.assertRaises(FileNotFoundError):
                    checkpoint.pair(PRIVATE, task, 489)

    def test_pair_rejects_upstream_fingerprint_change(self):
        binding = dict(family=489, version='A', task='support', audit='match', sha256_lf={'old': 'old'})
        with (
            patch.object(checkpoint, 'read', return_value=binding),
            patch.object(record, 'fingerprints', return_value={'new': 'new'}),
        ):
            with self.assertRaises(ValueError):
                checkpoint.pair(PRIVATE, 'support', 489)

    def test_fixed_and_closed_score_routes_use_different_inputs(self):
        study, base, archive = (PRIVATE / item for item in ('study', 'base', 'closed'))
        with (
            patch.object(checkpoint, 'fingerprints', return_value={}),
            patch.object(checkpoint, 'digest', return_value='receipt'),
            patch.object(checkpoint, 'write_json'),
            patch.object(checkpoint.r, 'validate'),
            patch.object(checkpoint.op, 'validate'),
            patch.object(checkpoint.cv, 'validate') as closed_certificate,
            patch.object(checkpoint.cv, 'observations', return_value=({}, {})) as closed_rows,
            patch.object(checkpoint.news, 'run') as fixed_run,
            patch.object(checkpoint.again, 'run') as closed_run,
        ):
            checkpoint.run(study, base, PRIVATE, None, 'A', 489, 'score')
            first = fixed_run.call_args.args
            self.assertEqual(first[:4], (study, base, 'A', PRIVATE / 'scoreA'))
            self.assertEqual(first[4].parent, base)
            closed_run.assert_not_called()
            closed_certificate.assert_not_called()
            with self.assertRaises(ValueError):
                checkpoint.run(study, base, PRIVATE, archive, 'B', 489, 'score')
            with self.assertRaises(ValueError):
                checkpoint.run(study, base, PRIVATE, None, 'B', 495, 'score')
            checkpoint.run(study, base, PRIVATE, archive, 'B', 495, 'score')
            second = closed_run.call_args.args
            self.assertEqual(second[:4], (study, base, 'B', PRIVATE / 'scoreB'))
            self.assertEqual(second[-1], checkpoint.paths(495))
            self.assertEqual(second[4](3, 'near'), ({}, {}))
            closed_rows.assert_called_once_with(base, 'B', 3, 'near')
            fixed_run.assert_called_once()
            closed_certificate.assert_called_once()

    def test_resource_replay_uses_its_own_version_budget_and_family(self):
        study, base, archive = (PRIVATE / item for item in ('study', 'base', 'closed'))
        source = iter(())
        with (
            patch.object(checkpoint, 'fingerprints', return_value={}),
            patch.object(checkpoint, 'digest', return_value='receipt'),
            patch.object(checkpoint, 'write_json'),
            patch.object(checkpoint.r, 'validate'),
            patch.object(checkpoint.op, 'validate'),
            patch.object(checkpoint.cv, 'validate'),
            patch.object(checkpoint.cv, 'families', return_value=source) as families,
            patch.object(checkpoint.resource, 'run') as run,
        ):
            checkpoint.run(study, base, PRIVATE, archive, 'B', 495, 'resources')
            families.assert_called_once_with(study, base, archive, 'B', 495)
            run.assert_called_once_with(495, 'B', source, PRIVATE / 'resourcesB', PRIVATE / 'budgetsB',
                                        inputs=checkpoint.paths(495))

    def test_support_rejects_missing_date_duplicate_or_replaced_rule(self):
        rows, scores = status_table()
        self.assertEqual(len(rows), 108)
        checkpoint.verify_dates(rows, scores)
        other = next(row for row in rows if row['policy'] != rows[0]['policy'])
        for tainted in (rows[1:], [rows[1], *rows[1:]], [other, *rows[1:]]):
            with self.assertRaises(ValueError):
                checkpoint.verify_dates(tainted, scores)

    def test_support_rejects_forged_flags_counts_and_cross_rule_substitution(self):
        rows, scores = status_table()
        for changes in (
            {'section': 'tail'}, {'layer': '1'}, {'opening_month': '1990-01'},
            {'neutral': 'unknown'}, {'paired': 'True'},
            {'expected_compressed': '512'}, {'missing_compressed': '1'}, {'missing_expanded': '4'},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                checkpoint.verify_dates([dict(rows[0], **changes), *rows[1:]], scores)
        copied = [dict(row, policy=rows[0]['policy']) for row in rows[27:54]]
        with self.assertRaises(ValueError):
            checkpoint.verify_dates([*copied, *rows[27:]], scores)

    def test_support_requires_complete_missing_pairs_and_shared_opening_count(self):
        rows, scores = status_table()
        i = next(i for i, row in enumerate(rows)
                 if row['layer'] == '0' and row['candidate'] == 'False')
        forged = dict(rows[i], missing_compressed='1', missing_expanded='4')
        with self.assertRaises(ValueError):
            checkpoint.verify_dates([*rows[:i], forged, *rows[i + 1:]], scores)

        rows, scores = status_table()
        policy = rows[0]['policy']
        feb, mar = [next(r for r in rows if r['policy'] == policy and r['date'] == date)
                    for date in ('2026-02', '2026-03')]
        for row, missing, factor in ((feb, 8, 4), (mar, 64, 8)):
            self.assertEqual((row['candidate'], row['paired']), ('True', 'True'))
            row.update(candidate='False', paired='False', missing_compressed=str(missing),
                       missing_expanded=str(factor * missing))
            scores[policy]['book']['candidate'] -= 1
            scores[policy]['book']['paired'] -= 1
        checkpoint.verify_dates(rows, scores)
        mar.update(missing_compressed='128', missing_expanded='1024')
        with self.assertRaises(ValueError):
            checkpoint.verify_dates(rows, scores)

    def test_support_requires_frozen_tables_and_consistent_versions(self):
        rows, scores = status_table()
        dirs = (PRIVATE / 'supportA', PRIVATE / 'supportB')
        paths = checkpoint.paths(489)
        file_hashes = {path: str(i) for i, path in enumerate(paths)}
        file_hashes.update({d / 'status.csv': 'status' for d in dirs})
        reports = [dict(id=501, depth=4, family=489, version=v, scores=copy.deepcopy(scores),
                        input_sha256={str(p): file_hashes[p] for p in paths},
                        local_sha256={'status.csv': 'status'}) for v in 'AB']
        audits = dict(zip((d / 'audit.json' for d in dirs), reports, strict=True))
        with (
            patch.object(checkpoint, 'read', side_effect=lambda p: copy.deepcopy(audits[p])),
            patch.object(checkpoint, 'check_hashes'),
            patch.object(checkpoint, 'digest', side_effect=file_hashes.__getitem__),
            patch.object(checkpoint, 'rows', return_value=rows),
        ):
            self.assertEqual(checkpoint.support(dirs, 489), scores)
            file_hashes[dirs[1] / 'status.csv'] = 'modified'
            with self.assertRaises(ValueError):
                checkpoint.support(dirs, 489)
            file_hashes[dirs[1] / 'status.csv'] = 'status'
            reports[0]['version'] = 'B'
            with self.assertRaises(ValueError):
                checkpoint.support(dirs, 489)

    def test_score_family_arm_and_order_are_bound(self):
        first = dict(id=492, arms={'fixed': 'four_step_neutral', 'news': 489})
        closure = dict(id=495, arms={'fixed': 489, 'news': 495})
        checkpoint.verify_score(first, 489)
        checkpoint.verify_score(closure, 495)
        for score, family in ((first, 495), (closure, 489),
                              (dict(closure, arms={'fixed': 495, 'news': 489}), 495),
                              (dict(first, arms={'fixed': 'four_step_neutral', 'news': 495}), 489)):
            with self.assertRaises(ValueError):
                checkpoint.verify_score(score, family)

    def test_compare_rejects_wrong_score_before_writing_comparison(self):
        pair = (PRIVATE / 'A', PRIVATE / 'B')
        with (
            patch.object(checkpoint, 'pair', return_value=pair),
            patch.object(checkpoint.pre, 'compare', return_value={'source': 489, 'totals': {'outcomes': {}}}),
            patch.object(checkpoint.resource, 'compare', return_value={'source': 489}),
            patch.object(checkpoint, 'support', return_value={}),
            patch.object(checkpoint.again, 'compare', return_value={'id': 495, 'arms': {'fixed': 489, 'news': 495}}),
            patch.object(checkpoint, 'write_json') as write,
            patch.object(checkpoint, 'private_directory', return_value=OUTPUT),
            patch.object(checkpoint, 'fingerprints', return_value={}),
            patch.object(checkpoint, 'digest', return_value='fake'),
        ):
            with self.assertRaises(ValueError):
                checkpoint.compare(PRIVATE, 489, OUTPUT)
            write.assert_not_called()

    def test_replay_rejects_child_directory_redirected_into_repository(self):
        target = PRIVATE / 'supportA'
        internal = record.ROOT / 'local' / 'checkpoint-test-redirect'
        normal_resolve = Path.resolve

        def resolve(path, *args, **kwargs):
            return internal if path == target else normal_resolve(path, *args, **kwargs)

        with (
            patch.object(Path, 'resolve', resolve),
            patch.object(checkpoint.r, 'validate', side_effect=AssertionError('began replay')),
            patch.object(checkpoint, 'fingerprints', return_value={}),
        ):
            with self.assertRaises(ValueError):
                checkpoint.run(PRIVATE, PRIVATE, PRIVATE, None, 'A', 489, 'support')

    def test_private_paths_inside_repository_are_rejected_before_work(self):
        inside = record.ROOT / 'local' / 'checkpoint-privacy-test'
        with (
            patch.object(checkpoint.r, 'validate', side_effect=AssertionError('ran evidence checks')),
            patch.object(checkpoint, 'fingerprints', return_value={}),
            patch.object(checkpoint, 'read', side_effect=AssertionError('read private evidence')),
        ):
            with self.assertRaises(ValueError):
                checkpoint.run(PRIVATE, PRIVATE, inside, None, 'A', 489, 'support')
            with self.assertRaises(ValueError):
                checkpoint.compare(PRIVATE, 489, inside)
            with self.assertRaises(ValueError):
                checkpoint.pair(inside, 'support', 489)


if __name__ == '__main__':
    unittest.main()
