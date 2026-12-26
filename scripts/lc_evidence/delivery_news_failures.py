"""#569. Read the signed #558 attempts and count failures over the full #560 window."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import numpy as np

from . import delivery_memory_report as report
from .record import ROOT, check_hashes, digest, fingerprints, read, require

REG = ROOT / 'references/lc_evidence_delivery_news_failures_20261226.json'
src = report.src
ck = src.verify.ck
credit = ck.credit
book = credit.risk.book
FILES = list(dict.fromkeys([*report.FILES, *book.FILES, REG, Path(__file__).resolve()]))
DAYS, PHASES = src.DAYS, ('direct', 'half', 'retry')
H = src.verify.H
EDGES = 16 * (8**H - 1) // 7
RAW = src.verify.arrival.s.deep.D['raw']
EXCEPTIONS = {
    'ValueError': 'domain', 'AssertionError': 'assertion', 'RuntimeWarning': 'warning',
    'LinAlgError': 'linear_algebra', 'ArithmeticError': 'arithmetic',
    'FloatingPointError': 'arithmetic', 'OverflowError': 'arithmetic', 'ZeroDivisionError': 'arithmetic',
}
STRICT = {'residual', 'fresh', 'early', 'client', 'pledged', 'toll', 'committed_own', 'unassigned',
          'net_fee', 'net_spot', 'planned', 'ds', 'j', 'c', 'collateral', 'debt_W', 'debt_I',
          *(f'consumption_{owner}' for owner in 'WIDF'),
          *(f'{name}_{route}' for route in book.ROUTES for name in ('own', 'toll', 'unused', 'material')),
          *(f'{name}_{route}' for route in book.ROUTES[:2]
            for name in ('arrival', 'use', 'old_feed', 'new_feed'))}
STATUSES = ('both_passed', 'high_only_failed', 'low_only_failed', 'both_failed', 'exception')
FAILURE_TYPES = ('original_tolerance', 'raw_equations', 'scaled_equations', 'solver_limit',
                 'other_original_checks', 'economic_boundary')


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


def _sha(value):
    return (isinstance(value, str) and len(value) == 64
            and all(c in '0123456789abcdef' for c in value))


def _private(path, base):
    path = path.resolve()
    require(path.is_relative_to(base) and path.is_file(), 'Complete private receipts in the study directory')
    blob = path.read_bytes()
    return json.loads(blob), sha256(blob).hexdigest()


def _margins(rows):
    require([(q['month'], q['n']) for q in rows] == [(j, 8**j) for j in range(H + 1)],
            'Complete representative margins')
    for q in rows:
        require(all(_finite(q[k]) for k in ('min_debt', 'net', 'gross'))
                and all(type(q[k]) is int and 0 <= q[k] <= q['n']
                        for k in ('over', 'binding', 'nonpositive', 'zero'))
                and bool(q['nonpositive']) == (q['net'] <= 0.)
                and bool(q['over']) == (q['min_debt'] < -RAW), 'Consistent fee and debt margins')
    return any(q['nonpositive'] for q in rows), any(q['over'] for q in rows)


def _check(check, recover):
    scan = check['scan']
    failed, bad = scan['failed'], scan['bad']
    require(scan['branches'] == EDGES and _finite(check['limit']) and check['limit'] >= 0.
            and all(_finite(v) and v > ck.threshold(k) for k, v in failed.items())
            and set(bad) <= {'strict', 'collateral', 'wealth', 'consumption_cap'}
            and all(_finite(v) and v <= 0. for v in bad.values()), 'Original signed scan')
    for k in ('raw', 'scaled', 'initial'):
        require(_finite(scan[k]) and scan[k] >= 0.
                and (scan[k] > ck.threshold(k)) == (k in failed)
                and (k not in failed or scan[k] == failed[k]), 'Same residual maxima and tolerance gates')
    require(_finite(scan['minimum']) and (scan['minimum'] == min(bad.values()) if bad else scan['minimum'] > 0.),
            'Original strict margin reduction')
    net, debt = _margins(check['margins'])
    require(type(check['passed']) is bool and check['passed'] == (
        not failed and not bad and not (net or debt) and check['limit'] <= RAW), 'Original signed acceptance')

    boundaries = set(bad) - {'strict'}
    if net:
        boundaries.add('net_fee')
    if debt or 'debt_floor' in failed:
        boundaries.add('debt_D_floor')
    if 'strict' in bad or 'debt_inherited' in failed:
        boundaries.update(recover(check))

    original = set(failed) - {'debt_floor', 'debt_inherited'}
    raw = bool(original & {'raw', 'leaf_raw'})
    scaled = bool(original & {'scaled', 'leaf_scaled'})
    solver = check['limit'] > RAW
    kinds = dict(original_tolerance=bool(original or solver), raw_equations=raw, scaled_equations=scaled,
                 solver_limit=solver, other_original_checks=bool(original - {'raw', 'leaf_raw', 'scaled', 'leaf_scaled'}),
                 economic_boundary=bool(boundaries))
    require(check['passed'] == (not any(kinds.values())), 'Every rejected sign has a diagnosed gate')
    return kinds, boundaries


def _step(step, sign, recover):
    label = step['label']
    if 'failure' in step:
        require('checks' not in step and step['failure'] in EXCEPTIONS, 'Original exception receipt')
        return 'exception', set(), set(), EXCEPTIONS[step['failure']]
    checks = step['checks']
    require('artifact' in step and [q['sign'] for q in checks] == [sign, sign - 1]
            and step['trace'] and checks[0]['limit'] == step['trace'][-1]['limit'],
            'The signed residual checks belong to this computed attempt')
    reasons, bounds = set(), set()
    for check in checks:
        kinds, names = _check(check, lambda q: recover(label, q))
        reasons.update(name for name, fired in kinds.items() if fired)
        bounds.update(names)
    high, low = [q['passed'] for q in checks]
    status = {(True, True): 'both_passed', (False, True): 'high_only_failed',
              (True, False): 'low_only_failed', (False, False): 'both_failed'}[high, low]
    return status, reasons, bounds, None


def _pair(row, recover):
    steps = row['steps']
    require(type(row['passed']) is bool and 1 <= len(steps) <= 3
            and tuple(q['label'] for q in steps) == PHASES[:len(steps)], 'Original step order')
    labels = {q['label']: _step(q, row['key']['sign'], recover) for q in steps}
    direct = labels['direct'][0] == 'both_passed'
    half = len(steps) >= 2 and labels['half'][0] == 'both_passed'
    require(direct == (len(steps) == 1) and half == (len(steps) == 3)
            and row['passed'] == (direct or (half and labels['retry'][0] == 'both_passed')),
            'No skipped continuation, premature stop, or halfway acceptance')
    return labels


def _recover(t, x, v, check):
    """Disaggregate strict book and inherited credit minima on the original support."""
    scan, all_margins = check['scan'], {}
    strict = 'strict' in scan['bad']
    inherited = 'debt_inherited' in scan['failed']
    prior = np.asarray(t.m.p.debt_floors)
    inherited_min = np.full(3, np.inf)
    for j, (states, controls) in enumerate(zip(x, v, strict=True)):
        width = 768 if j == H else 80
        for start in range(0, len(states), width):
            stop = min(start + width, len(states))
            a, u = states[start:stop], controls[start:stop]
            decision = t.allocation(a, u)
            batches = [(a, decision)]
            if j < H:
                future = ck.timed.transition(t, a, decision).reshape(-1, t.ns)
                future_controls = np.repeat(v[j + 1][8 * start:8 * stop], 2, axis=0)
                batches.append((future, t.allocation(future, future_controls)))
            for a, decision in batches:
                if strict:
                    fields = book.detail(t, a, decision)['margins']
                    require(set(fields) - {'urgency', 'inv', 'debt_D'} == STRICT, 'Original named book inequalities')
                    ck.combine(all_margins, {k: fields[k].min() for k in STRICT}, True)
                if inherited:
                    inherited_min = np.minimum(inherited_min, (a[:, 11:14] - prior).min(axis=0))
    names = set()
    if strict:
        require(abs(min(all_margins.values()) - scan['bad']['strict']) <= ck.threshold('initial'),
                'Original strict minimum reconstructed')
        names.update(name for name, value in all_margins.items() if value <= 0.)
    if inherited:
        limit = ck.threshold('debt_inherited')
        require(abs(-min(inherited_min) - scan['failed']['debt_inherited']) <= ck.threshold('initial'),
                'Original inherited debt minimum reconstructed')
        names.update(f'inherited_debt_{owner}_floor' for owner, value in zip('WID', inherited_min, strict=True)
                     if value < -limit)
    require(names, 'An aggregated economic failure must resolve to a named inequality')
    return names


def _readback(base, ix, mode, stamp):
    t = None

    def recover(folder, row, label, check):
        nonlocal t
        if t is None:
            t, _, seal, _, _ = src.prepare(base, ix, mode, 'B')
            require(stamp == seal, 'Same signed design for detailed margin readback')
        step = next(q for q in row['steps'] if q['label'] == label)
        path = (folder / (label + '.npz')).resolve()
        require(path.is_relative_to(base) and digest(path) == step['artifact'], 'Original candidate for margin readback')
        with np.load(path, allow_pickle=False) as arrays:
            require(set(arrays.files) == {z + str(j) for z in 'xv' for j in range(H + 1)}, 'Complete candidate arrays')
            x, v = [[arrays[z + str(j)] for j in range(H + 1)] for z in 'xv']
        src.verify.informed._layout(x, v)
        original = t.s
        try:
            key = dict(row['key'], sign=check['sign'])
            t.s = src.root(t, key, .5 if label == 'half' else 1.)
            states = src.old.b.states(t, v)
            for j, (saved, restored) in enumerate(zip(x, states, strict=True)):
                shift = np.zeros_like(restored)
                if key['sign'] != row['key']['sign']:
                    shift[:, 3] = 2. * t.m.p.shock_scales[3] * t.m.p.shock_persistence[3]**j
                require(ck.peak(saved - restored - shift) <= ck.threshold('initial'),
                        'Saved candidate and reconstructed collateral twin')
            return _recover(t, states, v, check)
        finally:
            t.s = original

    return recover


def _counts(rows):
    stages = {phase: dict(attempted=0, **dict.fromkeys(STATUSES + FAILURE_TYPES, 0),
                          original_and_boundary=0, by_boundary=Counter(), by_exception=Counter()) for phase in PHASES}
    final = Counter(dict.fromkeys(STATUSES, 0))
    half_then_failed = 0
    for labels in rows:
        last = labels['retry' if 'retry' in labels else 'direct'][0]
        final[last] += 1
        half_then_failed += int('retry' in labels and last != 'both_passed')
        for phase, (status, reasons, boundaries, error) in labels.items():
            stage = stages[phase]
            stage['attempted'] += 1
            stage[status] += 1
            for reason in reasons:
                stage[reason] += 1
            stage['original_and_boundary'] += int({'original_tolerance', 'economic_boundary'} <= reasons)
            stage['by_boundary'].update(boundaries)
            if error is not None:
                stage['by_exception'][error] += 1
    return dict(pairs=sum(final.values()), accepted=final['both_passed'], rejected=sum(final.values()) - final['both_passed'],
                half_passed_full_failed=half_then_failed, final=dict(final), stages=stages)


def _crosscheck(issued, seen, scans, counts):
    audit = issued['audit']
    accepted = counts['accepted']
    require(len(seen) == counts['pairs'] == 176 and len(scans) == 2 * accepted
            and audit == dict(attempts=176, accepted=accepted, retries=counts['stages']['retry']['attempted'],
                              branches=sum(z['branches'] for z in scans),
                              **{'max_' + k: max((z[k] for z in scans), default=None)
                                 for k in ('initial', 'raw', 'scaled')}), 'Same #560 acceptance and original residual census')
    coverage = issued['scored']['coverage']
    missing = {d: [k for k in range(8) if not seen[d, k]] for d in DAYS}
    require(coverage['targets'] == len(DAYS) == 22
            and coverage['dates'] == [d for d in DAYS if not missing[d]]
            and {d: r['missing_pairs'] for d, r in coverage['missing'].items()}
            == {d: q for d, q in missing.items() if q}, 'Same complete and incomplete target dates')


def run(base, ix, mode):
    """Return whole-period counts for a group after its two sealed #560 editions."""
    base = Path(base).resolve()
    require(not base.is_relative_to(ROOT) and type(ix) is int and (ix, mode) in src.old.h.r.keys()
            and read(REG)['id'] == 569, 'Registered design and a private study outside the repository')
    proof = fingerprints(FILES)
    group = f'i{ix}_{mode}'
    home = base / '历史核验560' / group
    a, b = [home / edition / 'audit.json' for edition in 'AB']
    (issued, _), (replica, _) = [_private(path, base) for path in (a, b)]
    require(not a.samefile(b) and issued == replica, 'Separate matching #560 A and B audits')
    check_hashes(issued, report.FILES)
    scored = issued['scored']
    check_hashes(scored, report.score.FILES)
    require((scored['id'], scored['family'], scored['policy']) == (559, 558, group), 'Same private score')
    local = base / '历史支撑557' / group / 'audit.json'
    signed, local_hash = _private(local, base)
    check_hashes(signed, src.support.FILES)
    require(issued['local'] == local_hash, 'The same signed tangent proposal')

    root = base / '开盘扰动558'
    source_proof = fingerprints(src.FILES)
    stamp, seen, scans, rows = None, {}, [], []
    for lane in range(2):
        folder = src.path(root, ix, mode, lane)
        (index, seal), (review, _) = [_private(folder / name, base) for name in ('index.json', 'review.json')]
        entries = index['items']
        current = {k: v for k, v in index.items() if k not in ('lane', 'items')}
        require(_sha(current['origin']) and current == dict(id=558, ix=ix, mode=mode, local=local_hash,
                                                             origin=current['origin'], sha256_lf=source_proof)
                and (stamp is None or current == stamp) and index['lane'] == lane
                and [(z['day'], z['pair']) for z in entries] == [(d, k) for d in DAYS for k in range(lane, 8, 2)]
                and all(type(z['passed']) is bool and _sha(z['receipt']) for z in entries)
                and review == dict(first=seal, edition='B', accepted=sum(z['passed'] for z in entries)),
                'Complete matching #558 lane and B seal')
        if stamp is None:
            stamp = current
            recover = _readback(base, ix, mode, stamp)
        for entry in entries:
            day, k = entry['day'], entry['pair']
            sub = folder / day / f'pair{k}'
            row, approval = _private(sub / 'audit.json', base)
            key = row['key']
            require(approval == entry['receipt'] and row['passed'] == entry['passed']
                    and key == dict(**stamp, day=day, sign=2*k + 1, month=key['month'], layer=key['layer'],
                                    cover=key['cover'], ratio=key['ratio'],
                                    delta=signed['details'][day]['response']['nearest']['control'])
                    and type(key['layer']) is int and key['layer'] in (1, 2), 'Exact signed day, pair and candidate')
            rows.append(_pair(row, lambda label, check: recover(sub, row, label, check)))
            seen[day, k] = row['passed']
            if row['passed']:
                scans.extend(q['scan'] for q in row['steps'][-1]['checks'])
    counts = _counts(rows)
    _crosscheck(issued, seen, scans, counts)
    require(proof == fingerprints(FILES), 'Unchanged source fingerprints')
    return dict(id=569, group=group, months=len(DAYS), **counts)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base', type=Path, required=True)
    cli.add_argument('--ix', type=int, required=True)
    cli.add_argument('--mode', choices=('free', 'near'), required=True)
    try:
        result = run(**vars(cli.parse_args()))
    except (OSError, KeyError, TypeError, ValueError, AssertionError, ArithmeticError, RuntimeWarning,
            np.linalg.LinAlgError) as error:
        raise SystemExit(f'#569 could not verify the complete private receipts ({type(error).__name__}).') from None
    print(json.dumps(result, indent=2, allow_nan=False))
