"""Offline audit of the six private source inventories. No network or model calls.

A receipt without the response body cannot authenticate the response. References
to the same original are checked individually and counted once by resolved path.
Only category totals and the manifest digest may leave the private archive.
"""
import csv
import hashlib
import io
import json
from pathlib import Path
import re

from .record import ROOT, require

FILES = [Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_industry_sources.py']
GROUPS = ('产能开工', '库存分版', '需求与物价', '排产首发', '独立实物流', '原料与冶炼')
BODY = {'.html', '.htm', '.pdf', '.jpg', '.jpeg', '.xlsx', '.xls'}


def _hash(value):
    require(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value), 'SHA-256 required')
    return value


def _path(root, name):
    """Private manifest members are relative to their designated directory."""
    rel = Path(name)
    require(name and not rel.anchor and '..' not in rel.parts, 'Invalid manifest member')
    path = (root/rel).resolve()
    require(path.is_relative_to(root.resolve()), 'Escaping manifest member')
    return path


def _rows(items, key):
    require(items and len({r[key] for r in items}) == len(items)
            and all(r[key] and None not in r and None not in r.values() for r in items),
            'Expected complete, unique inventory entries')
    return items


class _Audit:
    def __init__(self, folder, study):
        self.folder = folder
        self.roots = {'study': study, 'orig': study.parents[1]/'IC-DSGE'/'data',
                      'project': ROOT/'data'}
        self.manifests = {}
        self.files = {}
        self.rows = []
        self.candidates = []

    def receipts(self, name, folder, key, expected=None):
        items = _rows(self.manifest(name, expected), key)
        found = {f.stem for f in _path(self.folder, folder).glob('*.json')}
        require(found == {r[key] for r in items}, 'Receipt directory and index disagree')
        return items

    def manifest(self, name, expected=None):
        path = _path(self.folder, name)
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        require(expected is None or sha == _hash(expected), 'Manifest fingerprint mismatch')
        self.manifests[path.relative_to(self.folder).as_posix()] = sha
        text = data.decode('utf-8-sig')
        if path.suffix == '.csv':
            reader = csv.DictReader(io.StringIO(text, newline=''))
            require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
                    'Ambiguous source header')
            return list(reader)
        return json.loads(text)

    def saved(self, source, key, path, sha, size=None, status='saved', candidate=False):
        path = path.resolve()
        require(any(path.is_relative_to(q.resolve()) for q in self.roots.values())
                and path.is_file(), 'Missing or unexpected private input')
        n = path.stat().st_size
        require(n > 0 and (size is None or str(n) == str(size)), 'Original byte count mismatch')
        if path not in self.files:
            h = hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda: f.read(1 << 20), b''):
                    h.update(block)
            self.files[path] = h.hexdigest()
        require(self.files[path] == _hash(sha), 'Original SHA-256 mismatch')
        record = dict(source=source, key=key, file=str(path), sha256=sha, bytes=n, status=status)
        (self.candidates if candidate else self.rows).append(record)

    def missing(self, source, key, response=None, status=None):
        state = 'response_only' if response else 'not_saved'
        self.rows.append(dict(source=source, key=key, status=state, http=status,
                              response_sha256=_hash(response) if response else None))

    def complete(self, *folders):
        for folder in folders:
            base = _path(self.folder, folder)
            stored = {p.resolve() for p in base.rglob('*') if p.suffix.lower() in BODY}
            require(stored and stored <= self.files.keys(), 'Unlisted stored original')

    def result(self):
        receipts = json.dumps(self.manifests, ensure_ascii=False, sort_keys=True,
                              separators=(',', ':')).encode()
        verified = [r for r in self.rows if 'file' in r]
        counts = {k: sum(r['status'] == k for r in self.rows)
                  for k in ('not_saved', 'response_only', 'shell_only', 'saved_local_copy')}
        n = len(self.rows)
        require(n == len(verified)+counts['not_saved']+counts['response_only'] and verified,
                'Incomplete private inventory')
        summary = dict(records=n, verified=len(verified), unique_files=len({r['file'] for r in verified}),
                       distinct_sha256=len({r['sha256'] for r in verified}), **counts,
                       candidates_verified=len(self.candidates), manifests=len(self.manifests),
                       manifest_sha256=hashlib.sha256(receipts).hexdigest())
        return dict(manifests=self.manifests, records=self.rows, candidates=self.candidates), summary


def _capacity(a):
    for name in ('sources.csv', 'event_sources.csv'):
        for r in _rows(a.manifest(name), 'key'):
            a.saved(name, r['key'], _path(a.folder, r['raw_file']), r['sha256'], r['bytes'])
    # Individual public receipts include discarded searches and failed requests.
    for f in sorted((a.folder/'public').glob('*.json')):
        r = a.manifest('public/'+f.name)
        require(r['key'] == f.stem, 'Public receipt key')
        if r.get('file'):
            require(r['status'] == 200, 'Unexpected capacity response')
            a.saved('public', f.stem, _path(a.folder/'public', r['file']), r['sha256'])
        else:
            require(r['status'] != 200 and not r.get('sha256'), 'Unclassified capacity original')
            a.missing('public', f.stem, status=r['status'])
    a.complete('raw', 'public')


def _downloads(a, name, folder, key, status):
    for r in a.receipts(name, folder, key):
        tag = r[key]
        receipt = a.manifest(folder+'/'+tag+'.json')
        code = int(r[status])
        require(code == int(receipt.get('http_status', receipt.get('status')))
                and receipt['url'] == r.get('url', r.get('provider_url'))
                and receipt.get('final_url', '') == r['final_url']
                and all(str(receipt.get(col, '')) == r[col] for col in ('file', 'bytes', 'sha256')),
                'Receipt and manifest disagree')
        if r['file']:
            require(code == 200 and Path(r['file']).stem == tag, 'Unmatched saved download')
            a.saved(name, tag, _path(a.folder/folder, r['file']), r['sha256'], r['bytes'])
        else:
            require(code != 200 and not r['bytes'] and not r['sha256'], 'Unclassified missing download')
            a.missing(name, tag, status=code)
    a.complete(folder)


def _stock(a):
    _downloads(a, '来源.csv', '原件', 'source', 'status')


def _demand(a):
    _downloads(a, '补采原件_SHA256.csv', 'sources', 'id', 'http')
    name = '复用原件_SHA256.csv'
    for r in _rows(a.manifest(name), 'id'):
        p = Path(r['path'])
        require(p.is_absolute(), 'Absolute reuse path required')
        a.saved(name, r['id'], p, r['sha256'])


def _plans(a):
    index = a.manifest('SHA256.json')
    name = '原件索引.csv'
    for r in _rows(a.manifest(name, _hash(index[name])), 'code'):
        p = _path(a.folder, r['saved'])
        require(p.stem == r['code'], 'Saved plan code mismatch')
        a.saved(name, r['code'], p, r['sha256'], r['bytes'])
    name = '公开补查清单.csv'
    for r in a.receipts(name, '公开补查', 'code', _hash(index[name])):
        key, sha = r['code'], r['body_or_response_sha256']
        receipt = a.manifest('公开补查/'+key+'.json')
        code = int(r['status'])
        require(receipt['sha256'] == sha and receipt['status'] == code and r['saved'] in ('0','1')
                and receipt['url'] == r['url'],
                'Conflicting supplementary plan receipt')
        p = _path(a.folder/'公开补查', key+'.html')
        if r['saved'] == '1':
            a.saved(name, key, p, sha, receipt['bytes'])
        else:
            require(not p.exists(), 'Unexpected saved response')
            a.missing(name, key, sha, code)
    a.complete('原件', '公开补查')


def _physical(a):
    name = 'source_manifest.json'
    for r in _rows(a.manifest(name), 'file'):
        key, status = r['file'], r['status']
        p = _path(a.folder/'originals', key)
        if status == 'not_saved':
            require(not p.exists() and not r.get('sha256') and r.get('error'), 'Unclassified failure')
            a.missing(name, key, status=r['error'])
        else:
            require(status in ('saved', 'shell_only', 'saved_local_copy'), 'Unknown source status')
            a.saved(name, key, p, r['sha256'], r['bytes'], status)
    a.complete('originals')


def _raw(a):
    name = '复算签名.json'
    registry = a.manifest(name)
    for k,r in registry['sources'].items():
        p = Path(r['path'])
        a.saved(name, k, p if p.is_absolute() else _path(ROOT, r['path']), r['sha256'])
    for f,sha in registry['public_checks'].items():
        data = a.manifest(f, _hash(sha))
        if f == '本地来源.json':
            for digest, obj in data['xlsx'].items():
                for root, path in obj['files']:
                    a.saved(f, root, _path(a.roots[root], path), digest, candidate=True)
            for root,path,digest in data['hints']:
                a.saved(f, root, _path(a.roots[root], path), digest, candidate=True)
        else:
            for i,r in enumerate(data if isinstance(data, list) else [data]):
                a.missing(f, i, _hash(r['sha256']), r.get('status'))
    require(a.candidates and any(r['status'] == 'response_only' for r in a.rows),
            'Expected both the offline scan and the web receipts')


def inspect(lab):
    """Return private per-record details and anonymous aggregate coverage."""
    lab = Path(lab).resolve()
    require(not lab.is_relative_to(ROOT), 'Private inventories must remain outside the repository')
    root = _path(lab, '长期补采_20261229')
    detail, summary = {}, {}
    readers = (_capacity, _stock, _demand, _plans, _physical, _raw)
    for label,reader in zip(GROUPS, readers, strict=True):
        audit = _Audit(_path(root, label), lab.parent.parent)
        reader(audit)
        detail[label], summary[label] = audit.result()
    return detail, summary
