"""Audit completed #611 archives and their signed #571 and BOTH #607 predecessors."""

import argparse
import json
import math
from pathlib import Path

from . import dispatch_guard_solve as guard, dispatch_receipts as seals
from .record import fingerprints, require


NODES = (1, 8, 64, 512, 4096)
THRESHOLDS = dict(transition_plan='transition', shock_all='shock', paid_carry='transition')
TALLIES = ('inherited', 'resolved', 'unaccepted', 'recorded_numerical_exceptions')
FATAL = ('Incompatible opening stock', 'Only canonical real and complex blocks',
         'No fast path in final replay', 'Mismatch on scaled leaf update or derivative')


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _count(value, n):
    return type(value) is int and 0 <= value <= n


def _checks(rows, pair, fraction, limit):
    threshold = guard.audit.ck.threshold
    require(type(rows) is list and len(rows) == 2, 'Two signed guard checks required')
    for row, sign in zip(rows, (2*pair+1, 2*pair), strict=True):
        require(set(row) == {'sign', 'fraction', 'branches', 'passed', 'limit', 'counts',
                             'failed', 'bad', 'maxima', 'minima', 'margins'}
                and type(row['sign']) is int and row['sign'] == sign
                and _finite(row['fraction']) and row['fraction'] == fraction
                and type(row['branches']) is int and row['branches'] == 9360
                and seals._number(row['limit']), 'Both signed trees and complete branch coverage')
        for k in ('counts', 'margins'):
            require(type(row[k]) is list and len(row[k]) == len(NODES), 'Every registered layer required')
        for j, (n, count, margins) in enumerate(zip(NODES, row['counts'], row['margins'], strict=True)):
            require(set(count) == {'layer', 'n', 'binding', 'positive'} and count['layer'] == j
                    and type(count['layer']) is int and count['n'] == n and type(count['n']) is int
                    and _count(count['binding'], n)
                    and (_count(count['positive'], n) if j < 4 else count['positive'] is None),
                    'Invalid stock floor layer coverage')
            require(set(margins) == {'month', 'n', 'min_debt', 'net', 'gross',
                                    'over', 'binding', 'nonpositive', 'zero'}
                    and type(margins['month']) is int and margins['month'] == j
                    and type(margins['n']) is int and margins['n'] == n
                    and all(_finite(margins[k]) for k in ('min_debt', 'net', 'gross'))
                    and all(_count(margins[k], n) for k in ('over', 'binding', 'nonpositive', 'zero')),
                    'Invalid signed debt and fee layer coverage')
        require(type(row['maxima']) is dict and 'initial' in row['maxima']
                and all(seals._number(v) for v in row['maxima'].values())
                and type(row['minima']) is dict and row['minima']
                and all(_finite(v) for v in row['minima'].values()), 'Finite signed diagnostics required')
        failed = {k:v for k,v in row['maxima'].items() if v > threshold(THRESHOLDS.get(k, k))}
        bad = {k:v for k,v in row['minima'].items() if v <= 0.}
        ok = (row['limit'] <= threshold('raw') and not failed and not bad
              and not any(m['over'] or m['nonpositive'] for m in row['margins']))
        require(row['passed'] is ok and seals._same(row['failed'], failed) and seals._same(row['bad'], bad),
                'Signed guard verdict must match diagnostics')
    require(rows[0]['limit'] == limit, 'Trace must match the first signed guard check')


def _attempt(path, arm, listed, source):
    audit, sha = seals._receipt(path / 'audit.json')
    require(set(audit) == {'arm', 'source', 'steps', 'passed'} and sha == listed['sha']
            and audit['arm'] == arm and audit['source'] == source
            and audit['passed'] is listed['passed'], 'Wrong guard audit, parent or verdict')
    steps = audit['steps']
    require(type(steps) is list and 1 <= len(steps) <= 3, 'Registered continuation only')
    files = ['audit.json']
    outcome = 'unaccepted'
    exceptions = 0
    for j, (step, (label, fraction)) in enumerate(zip(steps, guard.base_solver.STEPS)):
        require(step['label'] == label, 'Wrong continuation label')
        more = j+1 < len(steps)
        if 'error' in step:
            require(set(step) == {'label', 'error', 'detail', 'trace'} and more == (j == 0),
                    'Invalid error step or continuation')
            detail = step['detail']
            require(type(detail) is str, 'Unclassified exception blocks formal acceptance')
            require(not any(reason in detail for reason in FATAL), 'Opening or acceleration parity exception')
            seals._error(step)
            exceptions += 1
            continue
        require(set(step) == {'label', 'trace', 'blocks', 'seconds', 'inherited', 'sha', 'checks'}
                and type(step['inherited']) is bool and seals._hash(step['sha'])
                and seals._number(step['seconds']), 'Invalid computed step')
        trace = step['trace']
        seals._trace(trace)
        counters = step['blocks']
        require(type(counters) is dict and set(counters) == {'blocks', 'checked', 'parents'}
                and all(type(n) is int and n >= 0 for n in counters.values())
                and (counters['blocks']+127)//128 <= counters['checked'] <= counters['blocks'],
                'Invalid acceleration parity counters')
        if step['inherited']:
            require(j == 0 and step['sha'] == source and len(trace) == 1,
                    'Inherited witness must bind the full unchanged parent')
        else:
            name = label+'.npz'
            require(seals._payload(path / name)[1] == step['sha'], 'Changed candidate bytes')
            files.append(name)
        checks = step['checks']
        _checks(checks, listed['pair'], fraction, trace[-1]['limit'])
        ok = all(row['passed'] for row in checks)
        require(more == ((j == 0 and max(row['limit'] for row in checks) > guard.audit.ck.threshold('raw'))
                         or (j == 1 and ok)), 'Continuation differs from the registered sequence')
        if fraction == 1. and ok:
            outcome = 'inherited' if step['inherited'] else 'resolved'
    require(audit['passed'] is (outcome != 'unaccepted'), 'Only a full accepted step may pass')
    seals._members(path, files=files)
    return outcome, exceptions


def _identity_source(base, rule, hashes):
    origins, refs = seals._origin(base, rule, hashes)
    for (day, pair), sha in refs.items():
        folder = base / '前期载荷571' / rule / f'lane{pair%4}' / day / f'pair{pair}'
        row, current = seals._receipt(folder / 'audit.json')
        require(current == sha and row['passed'] is True and row['key']['day'] == day
                and row['key']['sign'] == 2*pair+1, 'Signed #571 parent changed')
        steps = row['steps']
        require(type(steps) is list and 1 <= len(steps) <= 3
                and [s['label'] for s in steps] == [s[0] for s in guard.base_solver.STEPS[:len(steps)]],
                'Wrong #571 continuation sequence')
        names = ['audit.json']
        for step in steps:
            if 'artifact' in step:
                name = step['label']+'.npz'
                require(seals._hash(step['artifact']) and seals._payload(folder / name)[1] == step['artifact'],
                        'Changed #571 candidate bytes')
                names.append(name)
        last = steps[-1]
        require(last['label'] in ('direct', 'retry') and 'artifact' in last and 'failure' not in last
                and [c['sign'] for c in last['checks']] == [2*pair+1, 2*pair]
                and all(c['passed'] is True and c['scan']['branches'] == 9360 for c in last['checks']),
                'Missing complete, accepted #571 witness')
        seals._members(folder, files=names)
    return origins, refs


def _both_source(root, rule, origins, identity, stamp):
    seals._path(root / 'both', folder=True)
    seals._members(root / 'both' / rule, directories=[f'lane{i}' for i in range(4)])
    evidence, refs = [], {}
    for i in range(4):
        pairs, review = seals._lane(root, 'both', rule, i, origins, stamp, identity)
        require(review['passed'] == 44 and not refs.keys() & pairs.keys(),
                'All four signed BOTH lanes must pass without repeated pairs')
        refs.update(pairs)
        evidence.append(review)
    require(refs.keys() == identity.keys(), 'BOTH source must cover the same original pairs')
    return evidence, refs


def _lane(dest, arm, rule, lane, origins, source, stamp):
    folder = dest / arm / rule / f'lane{lane}'
    roster = guard.base_solver.lag.pairs(lane)
    days = dict.fromkeys(day for day, _ in roster)
    require(len(roster) == len(set(roster)) == 44 and len(days) == 22, 'Original lane roster')
    seals._members(folder, directories=days, files=('registration.json', 'index.json', 'review.json'))
    reg, reg_hash = seals._receipt(folder / 'registration.json')
    index, index_hash = seals._receipt(folder / 'index.json')
    review, review_hash = seals._receipt(folder / 'review.json')
    header = dict(id=611, arm=arm, rule=rule, lane=lane, origin=origins, sha256_lf=stamp)
    entries = index['entries']
    require(seals._same(reg, header) and seals._same(index, dict(header, entries=entries)),
            'Wrong #611 registration or source pins')
    require(type(entries) is list and all(set(z) == {'day', 'pair', 'sha', 'passed'}
                and type(z['pair']) is int and type(z['passed']) is bool and seals._hash(z['sha']) for z in entries)
            and [(z['day'], z['pair']) for z in entries] == roster, 'Wrong #611 ordered membership')
    require(seals._same(review, dict(index=index_hash, edition='B', passed=sum(z['passed'] for z in entries))),
            'B replay receipt must bind the same A-run index')
    for day in days:
        seals._members(folder / day, directories=[f'pair{k}' for d,k in roster if d == day])
    counts, pairs = dict.fromkeys(TALLIES, 0), []
    for (day, k), entry in zip(roster, entries, strict=True):
        outcome, errors = _attempt(folder / day / f'pair{k}', arm, entry, source[day,k])
        counts[outcome] += 1
        counts['recorded_numerical_exceptions'] += errors
        pairs.append(dict(day=day, pair=k, audit=entry['sha'], source=source[day,k], outcome=outcome))
    require(counts['inherited']+counts['resolved'] == review['passed'], 'B receipt verdicts disagree')
    return dict(lane=lane, registration=reg_hash, run_index=index_hash, review_b=review_hash,
                passed=review['passed'], counts=counts, pairs=pairs)


def collect(base, root, dest):
    """Return a private manifest after checking all 48 lanes without loading arrays."""
    base, root, dest = map(seals._root, (base, root, dest))
    dirs = (base, root, dest)
    require(not any(x.is_relative_to(y) for i,x in enumerate(dirs) for j,y in enumerate(dirs) if i != j),
            'Separate external baseline, BOTH and new archives required')
    watched = (guard.FILES, guard.base_solver.FILES, guard.base_solver.lag.FILES, [Path(__file__).resolve()])
    stamp, earlier, original, auditor = before = tuple(map(fingerprints, watched))
    arms, rules = guard.PLAN['arms'], guard.PLAN['rules']
    require(seals._same(arms, {'quarter':['identity', .25], 'half':['identity', .5], 'both_half':['both', .5]})
            and rules == ['i1_near', 'i1_free', 'i3_near', 'i3_free']
            and rules == guard.base_solver.PLAN['rules'], 'Fixed #611 design')
    seals._members(dest, directories=arms)
    for arm in arms:
        seals._members(dest / arm, directories=rules)
    contests, source_seals = {arm:{} for arm in arms}, {}
    for rule in rules:
        origins, identity = _identity_source(base, rule, original)
        both_seals, both = _both_source(root, rule, origins, identity, earlier)
        require(len(identity) == len(both) == 176, 'All original openings must be signed')
        source_seals[rule] = dict(identity=origins, both=both_seals)
        for arm, (kind, _) in arms.items():
            seals._members(dest / arm / rule, directories=[f'lane{i}' for i in range(4)])
            source = both if kind == 'both' else identity
            lanes = [_lane(dest, arm, rule, i, origins, source, stamp) for i in range(4)]
            pairs = [(z['day'], z['pair']) for lane in lanes for z in lane['pairs']]
            require(len(pairs) == len(set(pairs)) == 176 and set(pairs) == source.keys(),
                    'No repeated or omitted guard opening')
            counts = {k:sum(lane['counts'][k] for lane in lanes) for k in TALLIES}
            passed = sum(lane['passed'] for lane in lanes)
            contests[arm][rule] = dict(parent=607 if kind == 'both' else 571, passed=passed,
                                       complete_window=passed == 176, counts=counts, lanes=lanes)
    require(before == tuple(map(fingerprints, watched)), 'Source fingerprint drift during census')
    counts = {k:sum(g['counts'][k] for rows in contests.values() for g in rows.values()) for k in TALLIES}
    return dict(id=611, sha256_lf=stamp, auditor_sha256_lf=auditor, lanes=48, attempts=2112,
                counts=counts, source_seals=source_seals, groups=contests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('base', 'root', 'dest', 'out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    args = parser.parse_args()
    try:
        base, root, dest = map(seals._root, (args.base, args.root, args.dest))
        out = seals._root(args.out.parent) / args.out.name
        require(not any(out.is_relative_to(p) for p in (base, root, dest))
                and not out.exists() and not out.is_symlink(), 'Fresh external private report required')
        result = collect(base, root, dest)
        with out.open('x', encoding='utf8', newline='\n') as stream:
            json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        reason = str(exc) if type(exc) is ValueError and exc.args and str(exc) in {
            'Opening or acceleration parity exception', 'Unclassified exception blocks formal acceptance',
            'Attempt lacks a classified initialized numerical trace', 'Acceleration kernel exception blocks formal acceptance',
            'Opening feasibility exception blocks formal acceptance', 'All four signed BOTH lanes must pass without repeated pairs',
        } else type(exc).__name__
        parser.exit(1, f'#611 receipt census rejected the archives ({reason}).\n')
    print(json.dumps(dict(lanes=result['lanes'], attempts=result['attempts'], **result['counts'])))


if __name__ == '__main__':
    main()
