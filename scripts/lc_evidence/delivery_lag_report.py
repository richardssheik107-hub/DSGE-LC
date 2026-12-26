"""#572. Authenticate the #571 one-lag trials and report full-rule diagnostics."""

import argparse
import json
from math import isfinite
from pathlib import Path
import sys
from types import SimpleNamespace

from . import (delivery_lag as src, delivery_lag_physical as physical,
               delivery_memory_score as score, delivery_news_distance as distance)
from .delivery_history_release import validate_counts
from .delivery_update_report import coverage as score_coverage
from .record import ROOT, check_hashes, digest, fingerprints, private_directory, read, require, write_json


REG = ROOT/'references/lc_evidence_delivery_lag_report_20261226.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_lag_report_20261226.json'
FILES = list(dict.fromkeys([*src.FILES, *score.FILES, *distance.FILES, *physical.FILES,
                           REG, Path(__file__).resolve()]))
DESIGNS = tuple(src.prev.old.h.r.keys())
DAYS = tuple(src.DAYS)
N_PAIRS = len(DAYS)*8
PEAKS = ('initial', 'raw', 'scaled')
ECONOMICS = ('market', 'conditioning', 'physical')


def family_key(key):
    return '_'.join('571' if part == '558' else part for part in key.split('_'))


def relabel(value):
    """Re-label internal family keys at the persistence boundary."""
    if isinstance(value, list):
        return [relabel(item) for item in value]
    if isinstance(value, dict):
        out = {family_key(k): 571 if k == 'family' and item == 558 else relabel(item)
               for k, item in value.items()}
        require(len(out) == len(value), 'No duplicate output keys after identifying family 571')
        return out
    return value


MARKET = SimpleNamespace(ARMS=tuple(map(family_key, score.ARMS)),
                         CONTRASTS=tuple(tuple(map(family_key, pair)) for pair in score.CONTRASTS),
                         SCOPES=score.SCOPES, release=score.release)


def lane_paths(root, ix, mode):
    return [src.prev.path(root, ix, mode, lane) for lane in range(src.LANES)]


def attest(root, ix, mode, stamp):
    sealed, receipts = {}, []
    require(stamp['id'] == 571 and src.LANES == 4 and N_PAIRS == 176,
            'Exactly four lanes of the one-lag experiment')
    for lane, folder in enumerate(lane_paths(root, ix, mode)):
        index, review = folder/'index.json', folder/'review.json'
        a, b = read(index), read(review)
        entries = a['items']
        require(a == dict(**stamp, lane=lane, items=entries) and len(entries) == 44 and
                [(z['day'], z['pair']) for z in entries] == src.pairs(lane) and
                all(set(z) == {'day', 'pair', 'passed', 'receipt'} and type(z['passed']) is bool
                    and score.seq.r.fingerprint(z['receipt']) for z in entries) and
                b == dict(first=digest(index), edition='B', accepted=sum(z['passed'] for z in entries)),
                'Original #571 lane order and independent review')
        require(not sealed.keys() & {(z['day'], z['pair']) for z in entries}, 'Lanes cannot share pairs')
        sealed.update({(z['day'], z['pair']): z for z in entries})
        receipts.append(dict(index=digest(index), review=digest(review)))
    require(set(sealed) == {(d, k) for d in DAYS for k in range(8)}, 'Complete sealed rule')
    return sealed, receipts


def audit_counts(sealed, scored):
    missing = {d: [k for k in range(8) if not sealed[d, k]['passed']] for d in DAYS}
    expected = [d for d in DAYS if not missing[d]]
    coverage = scored['coverage']
    require(coverage['targets'] == len(DAYS) and coverage['dates'] == expected and
            {d: z['missing_pairs'] for d, z in coverage['missing'].items()} ==
            {d: v for d, v in missing.items() if v}, 'Each missing pair is retained through scoring')
    return dict(attempts=N_PAIRS, accepted=sum(z['passed'] for z in sealed.values()),
                complete_months=len(expected))


def validate_numerical(z, accepted, attempts):
    require(set(z) == {'retries', 'branches', *('max_'+k for k in PEAKS)}
            and type(z['retries']) is int and 0 <= z['retries'] <= attempts
            and type(z['branches']) is int and z['branches'] == 18720*accepted,
            'Original branch support and retry counts')
    for key in PEAKS:
        value = z['max_'+key]
        if accepted:
            require(type(value) in (int, float) and isfinite(value) and
                    0. <= value <= src.prev.verify.ck.threshold(key), 'Original #571 residual gate')
        else:
            require(value is None, 'No residual maximum for an empty fit')


def evaluate(base, ix, mode, edition):
    require(edition in ('A', 'B') and (ix, mode) in DESIGNS, 'One registered edition and rule')
    t, source, stamp, _, terms = src.prepare(base, ix, mode, edition)
    root = base/'前期载荷571'
    sealed, bindings = attest(root, ix, mode, stamp)
    _, info = src.prev.old.a.setup(base.parent, base, edition, ix, mode)
    panel = score.seq.market.panel(base.parent, edition)
    records = {d: {} for d in DAYS}
    seen, scans, retries = set(), [], 0

    def loader(d, k):
        nonlocal retries
        require((d, k) in sealed and (d, k) not in seen, 'Visit each signed pair once')
        seen.add((d, k))
        key, x, v = source(d, k)
        require(key['id'] == 571 and key['day'] == d and key['sign'] == 2*k+1,
                'The original #571 proposal for this pair')
        p = src.prev.path(root, ix, mode, k % src.LANES)/d/f'pair{k}'
        item = sealed[d, k]
        require(digest(p/'audit.json') == item['receipt'], 'Frozen #571 pair attempt')
        row, new = src.prev.load(t, p, key, False)
        require(row['passed'] == item['passed'] == (new is not None), 'Independent acceptance retained')
        retries += int(row['steps'][-1]['label'] == 'retry')
        if new is None:
            return None
        X, V = new
        src.prev.identity(t, x[0][0], X[0][0], terms[d]['response']['nearest']['control'])
        scans.extend(z['scan'] for z in row['steps'][-1]['checks'])
        records[d][k] = physical.collect(t, x, v, X, V, key['layer'])
        return x, v, X, V

    scored = score.score(t, loader, info, panel, base)
    audit = audit_counts(sealed, scored)
    require(seen == set(sealed) and len(scans) == 2*audit['accepted'], 'Full original audit population')
    numerical = dict(retries=retries, branches=sum(z['branches'] for z in scans),
                     **{f'max_{k}': max((z[k] for z in scans), default=None) for k in PEAKS})
    validate_numerical(numerical, audit['accepted'], audit['attempts'])
    flows = physical.summary(records, scored, panel)
    require((scored['id'], scored['family']) == (559, 558) and
            flows['covered'] == audit['complete_months'], 'Same internal scoring and physical support')
    full = audit['accepted'] == N_PAIRS
    diagnostics = None
    if full:
        fit = scored['conditioning_fit']
        require(fit['n'] == len(DAYS) and set(fit['monthly']) == set(terms) == set(DAYS),
                'The conditional error diagnostic uses the entire rule window')
        diagnostics = distance._counts(terms, fit['monthly'])
    note = dict(id=572, family=571, scored=relabel(scored), audit=audit, numerical=numerical,
                conditioning=diagnostics, physical=relabel(flows),
                market=relabel(score.summary(scored)) if full else None,
                local=stamp['local'], lanes=bindings, sha256_lf=fingerprints(FILES))
    store = base/'载荷核查572'/f'i{ix}_{mode}'/edition
    p = store/'audit.json'
    disk = json.loads(json.dumps(note, allow_nan=False))
    if not p.exists():
        write_json(private_directory(store)/p.name, disk)
    require(read(p) == disk, 'Unchanged private #572 reproduced edition')
    return disk


def projection(note):
    require((note['id'], note['family'], note['scored']['family']) == (572, 571, 571),
            'Only a #572 record labelled as family 571')
    full = note['audit']['accepted'] == N_PAIRS
    return dict(audit=note['audit'],
                **{k: note[k] if full else None for k in ('numerical', *ECONOMICS)})


def release(base):
    base = Path(base).resolve()
    require(not base.is_relative_to(ROOT) and read(REG)['id'] == 572, 'Registered private study')
    source, dest = (base/k for k in ('前期载荷571', '载荷核查572'))
    require(all(p.resolve().is_relative_to(base) and not p.resolve().is_relative_to(ROOT)
                for p in (source, dest)), 'Keep sources and reports under the authorized base')
    require(all((p/name).resolve().is_relative_to(base) and (p/name).is_file()
                for i, m in DESIGNS for p in lane_paths(source, i, m)
                for name in ('index.json', 'review.json')), 'Wait for all #571 index and review seals')
    before = fingerprints(FILES)
    groups = {}
    for i, m in DESIGNS:
        a, b = [evaluate(base, i, m, v) for v in 'AB']
        require(a == b, 'Private editions agree exactly')
        groups[f'i{i}_{m}'] = projection(a)
        print('Verified #572', i, m, a['audit']['accepted'], file=sys.stderr, flush=True)
    require(fingerprints(FILES) == before, 'Frozen #572 methods')
    q = dict(id=572, family=571, groups=groups, sha256_lf=before)
    portable(q)
    return q


def portable(q):
    check_hashes(q, FILES)
    require(set(q) == {'id', 'family', 'groups', 'sha256_lf'} and
            (q['id'], q['family']) == (read(REG)['id'], 571) == (572, 571) and
            set(q['groups']) == {f'i{i}_{m}' for i, m in DESIGNS}, 'Registered #572 aggregate schema')
    for row in q['groups'].values():
        require(set(row) == {'audit', 'numerical', *ECONOMICS}, 'Only authorized diagnostic sections')
        audit = row['audit']
        require(set(audit) == {'attempts', 'accepted', 'complete_months'} and
                all(type(v) is int for v in audit.values()) and audit['attempts'] == N_PAIRS and
                0 <= audit['accepted'] <= N_PAIRS, 'Every rule preserves all 176 attempts')
        n = audit['accepted']
        require(max(0, n-7*len(DAYS)) <= audit['complete_months'] <= n//8, 'Feasible target coverage bounds')
        if n < N_PAIRS:
            require(all(row[k] is None for k in ('numerical', *ECONOMICS)),
                    'Incomplete rule discloses coverage counts only')
            continue
        validate_numerical(row['numerical'], n, N_PAIRS)
        public = {k: row[k] for k in ECONOMICS}
        require(public == relabel(public), 'No family 558 measurement labels in #572')
        validate_counts(public)
        score_coverage(row['market'], n, MARKET, 'conditioning_fit')
        require(audit['complete_months'] == row['market']['common_months'] == row['conditioning']['months']
                == row['physical']['covered'] == row['physical']['expected'] == len(DAYS) and
                row['physical']['missing'] == 0 and
                set(row['physical']['diagnostics']) == {'544', '571', 'difference', 'net_exit'},
                'All economic diagnostics cover the same 22 targets')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    require(args.base or args.check, 'Authorized private inputs are needed for a new release')
    q = release(args.base) if args.base else read(PUBLIC)
    portable(q)
    if args.check:
        require(q == read(PUBLIC), 'The frozen portable #572 result matches')
        print('Verified #572', 'authorized' if args.base else 'portable')
    else:
        print(json.dumps(q, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
