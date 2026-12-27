"""#607 receipt census and byte verification. No solver or tree loader is called."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat

from . import dispatch_solve605 as solve, live_continuation as method
from .record import ROOT, fingerprints, require


HEX = re.compile(r'[0-9a-f]{64}')
NUMERICAL = re.compile(r'(?:overflow|divide by zero|invalid value) encountered in [a-zA-Z0-9_ ]+')
KEYS = ('alpha', 'raw', 'score', 'limit', 'merit')


def _path(path, *, folder):
    info = path.lstat()
    kind = stat.S_ISDIR if folder else stat.S_ISREG
    require(kind(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
            'Archive contains a non-ordinary object or reparse point')
    if not folder:
        require(info.st_nlink == 1, 'Archive file is a hard link')
    return info


def _root(path):
    path = Path(path).absolute()
    require('..' not in path.parts and not path.is_relative_to(ROOT), 'Private external archive required')
    for directory in (*reversed(path.parents), path):
        _path(directory, folder=True)
    require(path.resolve() == path, 'Redirected archive root')
    return path


def _members(path, directories=(), files=()):
    _path(path, folder=True)
    require(set(p.name for p in path.iterdir()) == set(directories) | set(files), 'Unexpected archive members')
    for name in directories:
        _path(path / name, folder=True)
    for name in files:
        _path(path / name, folder=False)


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_nlink


def _payload(path, retain=False):
    before = _path(path, folder=False)
    sha = hashlib.sha256()
    data = bytearray()
    with path.open('rb') as fd:
        require(_identity(os.fstat(fd.fileno())) == _identity(before), 'Archive object changed before read')
        while block := fd.read(1024*1024):
            sha.update(block)
            if retain:
                data.extend(block)
        require(_identity(os.fstat(fd.fileno())) == _identity(before), 'Archive object changed during read')
    require(_identity(_path(path, folder=False)) == _identity(before), 'Archive object changed after read')
    return data, sha.hexdigest()


def _object(parts):
    result = dict(parts)
    require(len(result) == len(parts), 'Receipt has duplicate keys')
    return result


def _float(data):
    value = float(data)
    require(math.isfinite(value), 'Receipt contains a nonfinite number')
    return value


def _receipt(path):
    data, sha = _payload(path, retain=True)
    return json.loads(data, object_pairs_hook=_object, parse_float=_float, parse_constant=_float), sha


def _hash(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def _same(a, b):
    # Equality distinguishes bool from a JSON number, including inside a list.
    def canonical(value):
        return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return canonical(a) == canonical(b)


def _number(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0.


def _trace(trace):
    cap = method.P['iterations']
    alpha = {2.**(-i) for i in range(method.P['backtrack']+1)}
    require(type(trace) is list and 1 <= len(trace) <= cap+1,
            'Attempt lacks a classified initialized numerical trace')
    for j, row in enumerate(trace):
        require(set(row) == set(KEYS) and all(_number(row[k]) for k in ('alpha', 'limit', 'merit'))
                and all(type(row[k]) is list and len(row[k]) == 5 and
                        all(_number(z) for z in row[k]) for k in ('raw', 'score')),
                'Invalid numerical trace fields')
        require(row['limit'] == max(*row['raw'], *row['score']) and
                row['merit'] >= max(row['raw']), 'Invalid original residual maximum')
        if j == 0:
            require(row['alpha'] == 0., 'Missing initialized trace point')
        else:
            prev = trace[j-1]
            require(row['alpha'] in alpha and prev['limit'] > method.P['internal']
                    and row['merit'] < prev['merit'], 'Unregistered numerical trace step')


def _error(step):
    label, detail = step['error'], step['detail']
    require(type(label) is str and type(detail) is str and 0 < len(detail) <= 220,
            'Unclassified exception metadata')
    require('Survey cover cannot fund the opening batch' not in detail,
            'Opening feasibility exception blocks formal acceptance')
    require(not any(mark in detail for mark in (
        'Mismatch on scaled leaf update or derivative', 'Only intact canonical tree methods',
        'Restore full residual before audit', 'Scaled common worker leaf with carried feed',
    )), 'Acceleration kernel exception blocks formal acceptance')
    known = (label in ('FloatingPointError', 'RuntimeWarning') and NUMERICAL.fullmatch(detail)
             or label == 'LinAlgError' and detail == 'Singular matrix')
    require(bool(known), 'Unclassified exception blocks formal acceptance')
    _trace(step['trace'])


def _attempt(path, arm, listed, source=None):
    audit, sha = _receipt(path / 'audit.json')
    require(sha == listed['sha'] and set(audit) == {'arm', 'source', 'steps', 'passed'}
            and audit['arm'] == arm and _hash(audit['source']) and
            (source is None or audit['source'] == source) and
            audit['passed'] is listed['passed'], 'Same listed attempt, source and verdict')
    steps = audit['steps']
    require(type(steps) is list and 1 <= len(steps) <= len(solve.STEPS), 'One registered continuation sequence')
    artifacts = ['audit.json']
    accepted = False
    errors = 0
    for j, (step, (label, fraction)) in enumerate(zip(steps, solve.STEPS)):
        require(step['label'] == label and _number(step['seconds']), 'Original step label and elapsed time')
        more = j+1 < len(steps)
        if 'error' in step:
            require(set(step) == {'label', 'error', 'detail', 'trace', 'seconds'}
                    and more == (j == 0), 'Invalid failed-step continuation')
            _error(step)
            errors += 1
            continue
        require(set(step) == {'label', 'sha', 'blocks', 'trace', 'seconds', 'checks'}
                and _hash(step['sha']), 'Unclassified computed step')
        _trace(step['trace'])
        blocks = step['blocks']
        require(type(blocks) is dict and set(blocks) == {'blocks', 'checked', 'parents'}
                and all(type(n) is int and n >= 0 for n in blocks.values())
                and (blocks['blocks']+127)//128 <= blocks['checked'] <= blocks['blocks'],
                'Invalid acceleration parity counters')
        checks = step['checks']
        k = listed['pair']
        require(type(checks) is list and len(checks) == 2 and
                [r['sign'] for r in checks] == [2*k+1, 2*k] and
                checks[0]['limit'] == step['trace'][-1]['limit'] and
                all(type(r['sign']) is int and type(r['fraction']) in (int, float)
                    and r['fraction'] == fraction and type(r['passed']) is bool and
                    type(r['branches']) is int and r['branches'] == 9360 and
                    _number(r['limit']) for r in checks), 'Both original signed trees and complete branch counts')
        name = label + '.npz'
        require(_payload(path / name)[1] == step['sha'], 'Candidate bytes differ from the archived receipt')
        artifacts.append(name)
        ok = all(c['passed'] for c in checks)
        require(more == ((j == 0 and max(c['limit'] for c in checks) > solve.screen.ck.threshold('raw'))
                         or (j == 1 and ok)), 'Unregistered continuation')
        accepted |= fraction == 1. and ok
    require(audit['passed'] is accepted, 'Only an accepted full step can pass')
    _members(path, files=artifacts)
    return sha, errors


def _lane(dest, arm, rule, lane_id, receipts, stamp, sources=None):
    require(arm in solve.PLAN['arms'] and rule in solve.PLAN['rules'] and
            type(lane_id) is int and 0 <= lane_id < solve.PLAN['lanes'], 'Original arm, rule and lane')
    require(type(receipts) is list and len(receipts) == 4 and
            all(set(a) == {'index', 'review'} and all(_hash(v) for v in a.values()) for a in receipts),
            'Four received original lane seals')
    folder = dest / arm / rule / f'lane{lane_id}'
    for directory in (dest / arm, dest / arm / rule, folder):
        _path(directory, folder=True)
    roster = solve.lag.pairs(lane_id)
    targets = tuple(dict.fromkeys(d for d, _ in roster))
    require(len(roster) == 44 and len(targets) == 22 and len(set(roster)) == 44, 'Fixed lane population')
    _members(folder, directories=targets, files=('registration.json', 'index.json', 'review.json'))
    header = dict(id=607, arm=arm, rule=rule, lane=lane_id, origin=receipts, sha256_lf=stamp)
    registration, registration_hash = _receipt(folder / 'registration.json')
    index, index_hash = _receipt(folder / 'index.json')
    review, review_hash = _receipt(folder / 'review.json')
    require(_same(registration, header) and _same(index, dict(header, entries=index['entries'])),
            'Exact registered source and solver bytes')
    entries = index['entries']
    require(type(entries) is list and len(entries) == 44 and
            all(set(z) == {'day', 'pair', 'passed', 'sha'} and type(z['pair']) is int
                and type(z['passed']) is bool and _hash(z['sha']) for z in entries) and
            [(z['day'], z['pair']) for z in entries] == roster, 'Exact ordered pair roster')
    passed = sum(z['passed'] for z in entries)
    require(_same(review, dict(index=index_hash, edition='B', passed=passed)), 'B review must bind the complete lane')
    for d in targets:
        _members(folder / d, directories=[f'pair{k}' for day, k in roster if day == d])
    audits = {}
    errors = 0
    for (d,k), z in zip(roster, entries, strict=True):
        audits[d,k], n = _attempt(folder / d / f'pair{k}', arm, z, sources[d,k] if sources else None)
        errors += n
    info = dict(registration=registration_hash, index=index_hash, review=review_hash, passed=passed,
                recorded_numerical_exceptions=errors)
    return audits, info


def lane(dest, arm, rule, lane_id, receipts):
    """Return the ordered (target, pair) -> audit SHA map of one sealed lane."""
    stamp = fingerprints(solve.FILES)
    result, _ = _lane(_root(dest), arm, rule, lane_id, receipts, stamp)
    require(stamp == fingerprints(solve.FILES), 'Solver source changed during lane audit')
    return result


def _origin(base, rule, stamp):
    origin = base / '前期载荷571' / rule
    _path(base / '前期载荷571', folder=True)
    _path(origin, folder=True)
    history = None
    receipts, sources = [], {}
    for lane_id in range(4):
        folder = origin / f'lane{lane_id}'
        _path(folder, folder=True)
        index, sha = _receipt(folder / 'index.json')
        review, seal = _receipt(folder / 'review.json')
        known = {k:v for k,v in index.items() if k not in ('lane', 'items')}
        if history is None:
            history = known
        require(set(known) == {'id', 'ix', 'mode', 'origin', 'local', 'sha256_lf'}
                and known['id'] == 571 and known['ix'] == int(rule[1]) and known['mode'] == rule[3:]
                and known['sha256_lf'] == stamp and _hash(known['origin']) and _hash(known['local'])
                and _same(known, history) and _same(index['lane'], lane_id), 'Same original signed #571 rule')
        entries = index['items']
        require([(z['day'],z['pair']) for z in entries] == solve.lag.pairs(lane_id) and
                all(set(z) == {'day','pair','receipt','passed'} and type(z['pair']) is int and
                    z['passed'] is True and _hash(z['receipt']) for z in entries) and
                _same(review, dict(first=sha, edition='B', accepted=44)), 'Original complete pair set and B approval')
        receipts.append(dict(index=sha, review=seal))
        for z in entries:
            d,k = z['day'],z['pair']
            require((d,k) not in sources, 'Original repeated pair')
            sub = folder / d / f'pair{k}'
            _path(folder / d, folder=True)
            _path(sub, folder=True)
            require(_payload(sub / 'audit.json')[1] == z['receipt'], 'Original attempt receipt changed')
            sources[d,k] = z['receipt']
    require(len(sources) == 176, 'Complete original pair population')
    for area, name, file, pin in (
        ('实报排产544', rule + '_d4', 'index.json', history['origin']),
        ('历史支撑557', rule, 'audit.json', history['local']),
    ):
        _path(base / area, folder=True)
        _path(base / area / name, folder=True)
        require(_payload(base / area / name / file)[1] == pin, 'Bound original upstream receipt changed')
    return receipts, sources


def collect(base, dest):
    """Validate and return a private 80-lane manifest; never read numerical arrays."""
    base, dest = _root(base), _root(dest)
    require(not dest.is_relative_to(base) and not base.is_relative_to(dest), 'Separate source and new archive')
    stamp, original = fingerprints(solve.FILES), fingerprints(solve.lag.FILES)
    auditor = [Path(__file__).resolve()]
    own = fingerprints(auditor)
    arms, rules = tuple(solve.PLAN['arms']), tuple(solve.PLAN['rules'])
    require(len(arms) == 5 and len(rules) == solve.PLAN['lanes'] == 4, 'Registered global population')
    _members(dest, directories=arms)
    origins = {r: _origin(base, r, original) for r in rules}
    groups = {}
    exceptions = 0
    for arm in arms:
        _members(dest / arm, directories=rules)
        groups[arm] = {}
        for rule in rules:
            _members(dest / arm / rule, directories=[f'lane{k}' for k in range(4)])
            receipts, sources = origins[rule]
            lanes = []
            seen = set()
            for lane_id in range(4):
                audits, seal = _lane(dest, arm, rule, lane_id, receipts, stamp, sources)
                require(not seen.intersection(audits), 'Repeated pair across candidate lanes')
                seen.update(audits)
                lanes.append(dict(seal, lane=lane_id, pairs=[
                    dict(day=d, pair=k, audit=h) for (d,k),h in audits.items()
                ]))
                exceptions += seal['recorded_numerical_exceptions']
            require(seen == set(sources), 'No suppressed targets in any registered arm or rule')
            passed = sum(z['passed'] for z in lanes)
            groups[arm][rule] = dict(passed=passed, complete_window=passed==176, lanes=lanes)
    require(stamp == fingerprints(solve.FILES) and original == fingerprints(solve.lag.FILES)
            and own == fingerprints(auditor),
            'Frozen source versions through full census')
    return dict(id=607, sha256_lf=stamp, auditor_sha256_lf=own, lanes=80, attempts=3520,
                recorded_numerical_exceptions=exceptions, origins={r:p[0] for r,p in origins.items()},
                groups=groups)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'dest', 'out'):
        cli.add_argument('--'+key, type=Path, required=True)
    args = cli.parse_args()
    try:
        base, dest, parent = _root(args.base), _root(args.dest), _root(args.out.parent)
        out = parent / args.out.name
        require(not out.is_relative_to(base) and not out.is_relative_to(dest)
                and not out.exists() and not out.is_symlink(), 'Fresh private report outside both archives')
        result = collect(base, dest)
        with out.open('x', encoding='utf8', newline='\n') as stream:
            json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as e:
        issue = str(e)
        if issue in {
            'Opening feasibility exception blocks formal acceptance',
            'Acceleration kernel exception blocks formal acceptance',
            'Unclassified exception blocks formal acceptance',
            'Attempt lacks a classified initialized numerical trace',
        }:
            cli.exit(1, issue+'\n')
        cli.exit(1, f'#607 receipt census rejected the archives ({type(e).__name__}).\n')
    print(json.dumps({k:result[k] for k in ('lanes','attempts','recorded_numerical_exceptions')}))


if __name__ == '__main__':
    main()
