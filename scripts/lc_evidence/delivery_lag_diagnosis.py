"""#580. Reconcile the steel-survey covariance and flow tests with #572."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from . import (delivery_informed_sensitivity as calendar, delivery_news_timing as timing,
               delivery_lag_report as lag, delivery_lag_covariance as cov, delivery_lag_envelope as flow)
from .record import ROOT, check_hashes, digest, fingerprints, read, require


REG = ROOT/'references/lc_evidence_delivery_lag_diagnosis_20261226.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_lag_diagnosis_20261226.json'
FILES = list(dict.fromkeys([*calendar.FILES, *timing.FILES, *lag.FILES, *cov.FILES, *flow.FILES,
                            lag.PUBLIC, REG, Path(__file__).resolve()]))
DAYS = list(lag.DAYS)
PLAN = read(REG)


def masks(links, flags):
    require(tuple(DAYS) == calendar.DAYS and set(flags) == set(DAYS)
            and len(DAYS) == 22 and all(type(x) is bool for x in flags.values()),
            'One pre-quote status for every target')
    cuts = calendar.perturbations(DAYS, links)
    early = np.array([flags[d] for d in DAYS])
    selected = dict(target=list(cuts['target']), announcement=list(cuts['announcement']),
                    before_quote=[early])
    require({k:len(v) for k,v in selected.items()} == PLAN['panels']
            and early.sum() == PLAN['before_quote_months']
            and all(z.shape == (22,) and z.dtype.kind == 'b' and z.sum() >= calendar.MIN
                    for group in selected.values() for z in group), 'Same full sensitive samples')
    return selected


def project(base, i, mode, edition, reference, subsets):
    """Rebuild the full original A/B score and retain the physical witnesses in memory."""
    label = f'i{i}_{mode}'
    audit = base/'载荷核查572'/label/edition/'audit.json'
    require(audit.resolve().is_relative_to(base), 'Keep evidence in the authorized tree')
    pin = digest(audit)
    note = read(audit)
    check_hashes(note, lag.FILES)
    require(lag.projection(note) == reference and note['audit']['accepted'] == 176,
            'Release nothing for a partial panel')
    t, get, stamp, _, terms = lag.src.prepare(base, i, mode, edition)
    data = base/'前期载荷571'
    sealed, bindings = lag.attest(data, i, mode, stamp)
    require(note['lanes'] == bindings and stamp['local'] == note['local'],
            'Original four lane reviews and tangent receipt')
    panel = lag.score.seq.market.panel(base.parent, edition)
    _, info = lag.src.prev.old.a.setup(base.parent, base, edition, i, mode)
    records = {d:{} for d in DAYS}

    def lookup(d, k):
        key, x, v = get(d, k)
        folder = lag.src.prev.path(data, i, mode, k % lag.src.LANES)/d/f'pair{k}'
        require(k not in records[d] and sealed[d,k]['passed']
                and digest(folder/'audit.json') == sealed[d,k]['receipt'], 'One retained #571 pair')
        row, result = lag.src.prev.load(t, folder, key, False)
        require(row['passed'] and result is not None, 'Numeric and economic checks both passed')
        X, V = result
        lag.src.prev.identity(t, x[0][0], X[0][0], terms[d]['response']['nearest']['control'])
        records[d][k] = lag.physical.collect(t, x, v, X, V, key['layer'])
        return x, v, X, V

    score = lag.score.score(t, lookup, info, panel, base)
    require(lag.audit_counts(sealed, score) == note['audit']
            and lag.relabel(lag.physical.summary(records, score, panel)) == reference['physical']
            and json.loads(json.dumps(lag.relabel(score), allow_nan=False)) == note['scored'],
            'Same prices, quantities, stock and conditioning values as the frozen experiment')
    out = dict(covariance=cov.summarize(note['scored'], subsets), envelope=flow.summarize(records, panel))
    lag.validate_counts(out)
    require(pin == digest(audit), 'Stable #572 receipt')
    return out


def release(base):
    root = Path(base).resolve()
    require(not root.is_relative_to(ROOT), 'Use the external authorized archive')
    proof = fingerprints(FILES)
    source = read(lag.PUBLIC)
    lag.portable(source)
    a, b = [calendar.clock_read(root.parent, v)[0] for v in 'AB']
    require(a == b, 'Same first announcements')
    keep = masks(a, timing.private_flags(root.parent))
    groups = {}
    for i, mode in lag.DESIGNS:
        label = f'i{i}_{mode}'
        ref = source['groups'][label]
        if ref['audit']['accepted'] != 176:
            groups[label] = None
            continue
        first, second = [project(root, i, mode, v, ref, keep) for v in 'AB']
        require(first == second, 'No edition-dependent result')
        groups[label] = first
        print('Verified #580', label, file=sys.stderr, flush=True)
    require(proof == fingerprints(FILES), 'Unchanged sources')
    item = dict(id=580, groups=groups, sha256_lf=proof)
    portable(item)
    return item


def check_flows(group):
    require(set(group) == set(cov.MODELS), 'Two separately relaxed sets')
    names = {'targets', 'joint_at_branch', 'joint_in_hull', 'marginals_only', 'production_feasible',
             'production_unreachable', 'fixed_exit_too_high', 'fixed_exit_too_low', 'fixed_exit_match',
             'fixed_direction_feasible', 'fixed_direction_impossible', 'direction_only'}
    names.update(k+end for k in ('production','change','exit') for end in ('_at_branch','_in_range'))
    for z in group.values():
        require(set(z) == names and all(type(x) is int and 0 <= x <= 22 for x in z.values())
                and z['targets'] == 22, 'No unsupported envelope statistic')
        n, j = z['production_feasible'], z['joint_in_hull']
        require(n + z['production_unreachable'] == 22 and n <= z['production_in_range']
                and n == z['fixed_exit_match'] + z['fixed_exit_too_high'] + z['fixed_exit_too_low']
                and n == z['fixed_direction_feasible'] + z['fixed_direction_impossible']
                and z['direction_only'] <= min(z['fixed_direction_feasible'], n-z['fixed_exit_match'])
                and z['fixed_exit_match'] <= j and z['joint_at_branch'] <= j
                and max(0, z['production_in_range']+z['change_in_range']-22)
                <= j+z['marginals_only'] <= min(z['production_in_range'], z['change_in_range'])
                and all(z[k+'_at_branch'] <= z[k+'_in_range'] for k in ('production','change','exit'))
                and z['joint_at_branch'] <= min(z['production_at_branch'],z['change_at_branch']),
                'Separate partitions for support, quantity and direction')


def frequencies(row, labels, n):
    require(isinstance(row, dict) and set(row) == set(labels)
            and all(type(z) is int and z >= 0 for z in row.values())
            and sum(row.values()) == n, 'Full sample of signed comparisons')


def check_covariance(c):
    require(set(c) == {'months','whole_window','mask_groups'} and c['months'] == 22 and
            set(c['mask_groups']) == set(PLAN['panels']), 'Original dates and perturbations')
    for k, r in [(None,c['whole_window']), *c['mask_groups'].items()]:
        n = PLAN['panels'][k] if k else 1
        require(set(r) == ({'masks'} if k else set()) | {'covariance','models'} and
                (not k or r['masks'] == n) and set(r['covariance']) == set(cov.SOURCES) and
                set(r['models']) == set(cov.MODELS), 'All comparisons')
        values = list(r['covariance'].values())
        for z in r['models'].values():
            require(set(z) == {'gap','contribution','replaced_covariance','largest_absolute'}
                    and set(z['contribution']) == set(z['replaced_covariance']) == set(cov.COMPONENTS),
                    'Four symmetric terms and their four single replacements')
            frequencies(z['largest_absolute'], cov.DOMINANT, n)
            values.extend([z['gap'], *z['contribution'].values(), *z['replaced_covariance'].values()])
        for value in values:
            if k:
                frequencies(value, cov.SIGNS, n)
            else:
                require(value in cov.SIGNS, 'Whole-window directions only')


def portable(q):
    check_hashes(q, FILES)
    parent = read(lag.PUBLIC)
    lag.portable(parent)
    require(set(q) == {'id','groups','sha256_lf'} and q['id'] == PLAN['id'] == 580 and
            set(q['groups']) == set(parent['groups']), 'No rule selection')
    lag.validate_counts(q['groups'])
    for name, result in q['groups'].items():
        full = parent['groups'][name]['audit']['accepted'] == 176
        require(full == (result is not None), 'No analysis with failed branches')
        if full:
            require(set(result) == {'envelope','covariance'}, 'Separate tests')
            check_flows(result['envelope'])
            check_covariance(result['covariance'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base', type=Path)
    cli.add_argument('--check', action='store_true')
    args = cli.parse_args()
    require(args.base or args.check, 'Need authorized evidence or a portable check')
    value = release(args.base) if args.base else read(PUBLIC)
    portable(value)
    if args.check:
        require(value == read(PUBLIC), 'Published support and covariance comparisons agree')
        print('Verified #580', 'authorized' if args.base else 'portable')
    else:
        print(json.dumps(value, indent=2, allow_nan=False))
