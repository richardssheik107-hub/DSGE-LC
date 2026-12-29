"""Offline source checks. The fixture original is this file, read-only."""
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from scripts.lc_evidence import dispatch_industry_sources as src


class SourceAuditTests(unittest.TestCase):
    def setUp(self):
        self.body = Path(__file__).resolve()
        self.sha = hashlib.sha256(self.body.read_bytes()).hexdigest()
        self.size = self.body.stat().st_size
        self.audit = src._Audit(self.body.parent, self.body.parent)

    def test_repeat_references_and_aggregate_privacy(self):
        a = self.audit
        a.manifests['https://private.invalid/folio'] = self.sha
        a.saved('one', 'private-label', self.body, self.sha, self.size, 'shell_only')
        a.saved('two', 'same', self.body, self.sha, str(self.size))
        a.saved('scan', 'also present', self.body, self.sha, candidate=True)
        a.missing('test', 'fail', status=403)
        a.missing('test', 'body absent', self.sha, 200)
        details, report = a.result()
        self.assertEqual((report['records'], report['verified'], report['unique_files'],
                          report['distinct_sha256']), (4, 2, 1, 1))
        self.assertEqual((report['shell_only'], report['not_saved'], report['response_only'],
                          report['candidates_verified']), (1, 1, 1, 1))
        self.assertEqual(details['records'][0]['file'], str(self.body))
        self.assertNotIn('file', details['records'][-1])
        for secret in ('private-label', 'private.invalid', self.body.name, self.sha):
            self.assertNotIn(secret, json.dumps(report))
        for k,v in report.items():
            if k == 'manifest_sha256':
                self.assertEqual(len(bytes.fromhex(v)), 32)
            else:
                self.assertIs(type(v), int)
        a.manifests['another'] = self.sha
        self.assertNotEqual(report['manifest_sha256'], a.result()[1]['manifest_sha256'])

    def test_repeated_file_still_requires_correct_hash_and_size(self):
        a = self.audit
        a.saved('one', 'same', self.body, self.sha, self.size)
        for sha, n in [('0'*64, self.size), (self.sha, self.size+1), ('', self.size)]:
            with self.subTest(sha=sha, n=n), self.assertRaises(ValueError):
                a.saved('two', 'same', self.body, sha, n)
        with self.assertRaises(ValueError):
            a.saved('test', 'gone', self.body.with_suffix('.absent'), self.sha)
        with self.assertRaises(ValueError):
            a.missing('receipt', 'invalid', 'not sha256')

    def test_malformed_or_forged_manifest(self):
        a = self.audit
        with patch.object(Path, 'read_bytes', return_value=b'key,key\nx,y\n'):
            with self.assertRaises(ValueError):
                a.manifest('table.csv')
        with patch.object(Path, 'read_bytes', return_value=b'key,value\nx,1\nx,2\n'):
            with self.assertRaises(ValueError):
                a.manifest('table.csv', '0'*64)
            with self.assertRaises(ValueError):
                src._rows(a.manifest('table.csv'), 'key')
        for name in ('../escape', str(self.body)):
            with self.assertRaises(ValueError):
                src._path(self.body.parent, name)
        with self.assertRaises(ValueError):
            src.inspect(src.ROOT)

    def test_missing_body_and_inconsistent_receipt(self):
        a = self.audit
        a.receipts = Mock(return_value=[dict(id='r', http='403', provider_url='u', final_url='v',
                                             file='', bytes='', sha256='')])
        receipt = dict(url='u', final_url='v', http_status=403)
        a.manifest = Mock(return_value=receipt)
        a.complete = Mock()
        src._downloads(a, 'index.csv', 'sources', 'id', 'http')
        self.assertEqual(a.rows[0]['status'], 'not_saved')
        for key, value in [('url', 'other'), ('http_status', 200), ('sha256', self.sha)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                a.manifest.return_value = dict(receipt, **{key: value})
                src._downloads(a, 'index.csv', 'sources', 'id', 'http')

    def test_orphaned_original_or_unlisted_receipt(self):
        a = self.audit
        with patch.object(Path, 'rglob', return_value=[self.body.with_suffix('.pdf')]):
            with self.assertRaises(ValueError):
                a.complete('folder')
        with patch.object(Path, 'glob', return_value=[self.body.with_suffix('.json')]):
            a.manifest = Mock(return_value=[dict(key='other')])
            with self.assertRaises(ValueError):
                a.receipts('table.csv', 'folder', 'key')

    def test_physical_shell_is_verified_separately(self):
        a = self.audit
        a.complete = Mock()
        a.saved = Mock()
        listing = [dict(file='shell.html', status='shell_only', bytes=8, sha256=self.sha),
                   dict(file='failed.pdf', status='not_saved', error='unavailable')]
        a.manifest = Mock(return_value=listing)
        src._physical(a)
        self.assertEqual(a.saved.call_args.args[-1], 'shell_only')
        self.assertEqual(a.rows[0]['status'], 'not_saved')
        listing[1]['status'] = 'skipped'
        with self.assertRaises(ValueError):
            src._physical(a)

    def test_all_six_families_in_fixed_order(self):
        names = ['_capacity', '_stock', '_demand', '_plans', '_physical', '_raw']
        def fixture(a):
            a.roots['study'] = self.body.parent
            a.saved('fixture', 'private', self.body, self.sha)
        with patch.multiple(src, **dict.fromkeys(names, fixture)):
            detail, summary = src.inspect(src.ROOT.parent/'private'/'lab')
        self.assertEqual(tuple(detail), src.GROUPS)
        self.assertEqual(tuple(summary), src.GROUPS)
        self.assertTrue(all(z['verified'] == 1 for z in summary.values()))


if __name__ == '__main__':
    unittest.main()
