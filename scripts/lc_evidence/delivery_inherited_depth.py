"""#526. Natural inheritance crossed with finite horizon in neutral #480 trees."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import delivery_horizon as horizon, delivery_inherited_month as month
from .record import ROOT, check_hashes, digest, fingerprints, private_directory, read, require, write_json


rep, market, b = horizon.rep, horizon.market, horizon.b
REG = ROOT / 'references/lc_evidence_delivery_inherited_depth_20261226.json'
DEPTHS = (4, 5)
CELLS = dict(reset_d4=(4, 1), inherited_d4=(4, 2), reset_d5=(5, 1), inherited_d5=(5, 2))
CONTRASTS = dict(
    inheritance_at_d4=('reset_d4', 'inherited_d4'),
    inheritance_at_d5=('reset_d5', 'inherited_d5'),
    same_remaining_depth=('reset_d4', 'inherited_d5'),
    extra_depth_with_inheritance=('inherited_d4', 'inherited_d5'),
)
FILES = list(dict.fromkeys([*market.FILES, Path(horizon.__file__).resolve(),
                           Path(month.__file__).resolve(), Path(month.sequences.__file__).resolve(),
                           REG, Path(__file__).resolve()]))


def secure_code():
    root = ROOT.resolve()
    require(all(not (p / '.git').exists() and not (p / '.git').is_symlink() for p in (root, *root.parents)),
            'Run in the authorized non-Git source copy')


def pairs():
    selected = {date: item['previous'] for date, item in month.targets().items()
                if item['kind'] == 'ordinary'}
    require(len(selected) == 18 and all(date not in ('2026-03', '2026-04') for date in selected),
            'Exact eighteen ordinary #523 pairs')
    return selected


def levels(z):
    y = np.column_stack([z[k] for k in ('spot', 'q', 'physical', 'forward')])
    require(np.isfinite(y).all() and np.min(y) > 0., 'Positive physical and market levels')
    return y


def edge(left, right):
    require(left.shape == (len(left), 4) and right.shape == (8 * len(left), 4)
            and len(left) > 0 and np.isfinite(left).all() and np.isfinite(right).all()
            and min(left.min(), right.min()) > 0., 'Eight physical continuations per dated parent')
    parent = np.repeat(left[:, :3], 8, axis=0)
    return np.column_stack([np.log(right[:, :3] / parent), np.log(right[:, 3] / right[:, 0])])


def reset_edge(rows):
    p, c = horizon.branch_arrays(rows, 0)
    return edge(levels({k: v.ravel() for k, v in p.items()}),
                levels({k: v.ravel() for k, v in c.items()}))


def prefix_edges(t, target, x, v):
    """Keep the naturally inherited state after each choice in the neutral tree."""
    require(t.depth in DEPTHS and len(x) == len(v) == 3 and target['layer'] == 0
            and 2 < t.depth, 'Ordinary three-layer nonterminal prefix')
    m = t.m
    survival = m.p.inventory_survival
    observed_opening = m.c0.q * target['opening']
    rep.close(x[0][0, 18] + m.e * x[0][0, 19] / survival, observed_opening)
    last = np.array([observed_opening])
    history = []
    for j, (states, controls) in enumerate(zip(x, v, strict=True)):
        n = 8**j
        require(states.shape == (n, 27) and controls.shape == (n, 32)
                and np.isfinite(states).all() and np.isfinite(controls).all(), 'Original neutral prefix layout')
        z = t.allocation(states, controls)
        y = levels(z)
        rep.close(z['physical'], z['inv'] + z['client'] + z['earmarked'])
        rep.close(z['physical_delivery'], z['ds'] + z['due'])
        if j:
            last = np.repeat(last, 8)
        rep.close(y[:, 2], survival * last + y[:, 1] - z['physical_delivery'], 1.e-8)
        if j + 1 < len(x):
            rep.close(t.move(states, z).reshape(-1, 27), x[j+1], b.K['state'])
        history.append(y)
        last = y[:, 2]
    return edge(*history[:2]), edge(*history[1:])


def read_prefix(t, folder, item, neutral, index):
    """Accept only the audited neutral root and read its first three layers."""
    name = neutral['trial']
    selected = index['calendar'][item['date']]
    require(selected['keep']['0'] == name and selected['target'] == item and int(neutral['shift']) == 0,
            'Exact neutral archived root')
    attempt, = [row for row in index['attempts'] if row['path'] == name]
    path = (folder / name).resolve()
    require(path.is_relative_to(folder) and path != folder and
            digest(month.private(path / 'audit.json')) == attempt['audit'], 'Sealed root attempt')
    note = read(path / 'audit.json')
    require(note['passed'] and attempt['passed'] and note['artifact'] == attempt['artifact'] and
            note['previous'] == attempt['previous'] and note['variation'] == 0
            and note['cover'] == item['opening'] and note['depth'] == t.depth
            and (note['ix'], note['mode'], note['origin'], note['policy']) ==
                (t.ix, t.mode, t.origin, t.artifact)
            and note['sha256_lf'] == t.names, 'Unchanged signed control domain and source')
    solution = month.private(path / 'solution.npz')
    require(digest(solution) == note['artifact'], 'Exact archived solution')
    with np.load(solution, allow_pickle=False) as z:
        saved, controls = ([z[f'{k}{j}'] for j in range(3)] for k in ('x', 'v'))
    t.s = b.inherited(t, item['opening'], 0)
    actual = b.states(t, controls)
    for got, recorded in zip(actual, saved, strict=True):
        rep.close(got, recorded, b.K['state'])
    return prefix_edges(t, item, actual, controls)


def bind(audit_folders):
    return {str(path): digest(month.private(path)) for path in audit_folders}


def depth_archive(base, vintage, key):
    archive, a, other = map(month.private, horizon.sources(base, 'book'))
    first, second = (rep.record(folder, archive, *key) for folder in (a, other))
    signature, (_, calendar, branches) = first
    require(first == second and signature['scope'] == 'book', 'Independent neutral A/B tree certificates')
    rule = rep.replicas(a, other, key)
    folder = month.private(b.group(archive, *key))
    index_file = month.private(folder / 'index.json')
    index = read(index_file)
    require(digest(index_file) == signature['index'] and set(index['calendar']) == set(vintage) and
            (index['ix'], index['mode'], index['depth']) == key and
            (index['policy'], index['origin']) == (rule['timing_source'], rule['origin']),
            'Exact archived policy and root calendar')
    accepted = horizon.accepted_roots(calendar, branches, index, vintage, 0)
    missing = {row['date']: row['status'] for row in calendar if int(row['shift']) == 0
               and row['status'] != 'accepted'}
    require(set(accepted) | set(missing) == set(vintage) and set(missing.values()) <= {'failed'},
            'Retain every missing neutral root')
    evidence = [index_file, *(b.group(path, *key) / name for path in (a, other)
                              for name in ('audit.json', 'replica.json', *rep.NAMES))]
    return folder, index, accepted, missing, rule, bind(evidence)


def depth_cells(t, depth, archive, vintage, schedule):
    folder, index, accepted, missing, rule, files = archive
    require((rule['actual_rule'], rule['timing_source'], rule['origin']) ==
            (rep.position(t), t.artifact, t.origin), 'Original technology, rule and frozen continuation source')
    t.depth = depth
    inherited = {}
    reset = {}
    for d in schedule:
        if d in accepted:
            reset[d] = reset_edge(accepted[d][1])
    for donor in sorted(set(schedule.values())):
        if donor not in accepted:
            continue
        neutral, rows = accepted[donor]
        first, second = read_prefix(t, folder, vintage[donor], neutral, index)
        rep.close(first, reset_edge(rows), b.K['state'])
        inherited[donor] = second
    return reset, inherited, missing


def evaluate(cells, schedule, observations):
    records = {}
    for target, donor in schedule.items():
        arms, failures = {}, {}
        for arm, (depth, layer) in CELLS.items():
            reset, inherited, missing = cells[depth]
            source = target if layer == 1 else donor
            y = (reset if layer == 1 else inherited).get(source)
            if y is None:
                failures[arm] = missing[source]
                continue
            require(y.shape == (8**layer, 4) and layer < depth, 'Complete nonterminal scored arm')
            arms[arm] = dict(anchor_target=source, child_layer=layer, steps_remaining=depth - layer,
                             outputs={scope: month.comparison(y, month.expected(observations, target, scope))
                                      for scope in month.OUTPUTS})
        records[target] = dict(previous=donor, arms=arms, missing=failures)
    return records


def summarize(records):
    for target, row in records.items():
        require(row['arms'].keys().isdisjoint(row['missing']) and
                row['arms'].keys() | row['missing'].keys() == CELLS.keys(), 'Account for every crossed cell')
        for name, arm in row['arms'].items():
            depth, layer = CELLS[name]
            source = target if layer == 1 else row['previous']
            require((arm['anchor_target'], arm['child_layer'], arm['steps_remaining']) ==
                    (source, layer, depth - layer), 'Same calendar and terminal distances at aggregation')
    selected = [row for row in records.values() if set(row['arms']) == set(CELLS)]
    result = dict(eligible=len(records), complete=len(selected),
                  missing={arm: Counter(row['missing'][arm] for row in records.values() if arm in row['missing'])
                           for arm in CELLS},
                  outputs={})
    for scope in month.OUTPUTS:
        by_arm = {arm: [row['arms'][arm]['outputs'][scope] for row in selected] for arm in CELLS}
        transitions = {}
        for name, (left, right) in CONTRASTS.items():
            stats = {}
            for test in month.GROUPS:
                support = Counter((a['support'][test], b['support'][test])
                                  for a, b in zip(by_arm[left], by_arm[right], strict=True))
                means = Counter((a['mean_match'][test], b['mean_match'][test])
                                for a, b in zip(by_arm[left], by_arm[right], strict=True))
                stats[test] = dict(support=dict(both=support[True, True], left_only=support[True, False],
                                                right_only=support[False, True], neither=support[False, False]),
                                   mean=dict(both=means[True, True], left_only=means[True, False],
                                             right_only=means[False, True], neither=means[False, False]))
            transitions[name] = stats
        result['outputs'][scope] = dict(cells={k: month.collect_arm(v) for k, v in by_arm.items()},
                                        transitions=transitions)
    return result


def run(study, base, dest, version):
    secure_code()
    require(version in ('A', 'B') and read(REG)['id'] == 526, 'Registered private edition')
    study, base, dest = map(month.private, (study, base, dest))
    destination = month.private(dest / version)
    require(not destination.exists(), 'Use a fresh private edition directory')
    stamp = fingerprints(FILES)
    vintage = b.vintages(study, version)
    require(vintage == b.vintages(study, 'B' if version == 'A' else 'A'), 'Same signed observation vintages')
    observations = market.panel(study, version)
    schedule = pairs()
    for d, earlier in schedule.items():
        a, z = vintage[earlier], vintage[d]
        require(a['layer'] == z['layer'] == 0 and month.advance(a['month'], 1) == z['month'],
                'Only the ordinary one-month earlier measured openings')
    result, bindings = {}, {}
    for ix in b.P['timings']:
        for mode in b.P['positions']:
            t, _ = b.construct(study, version, ix, mode, 4)
            archives = {depth: depth_archive(base, vintage, (ix, mode, depth)) for depth in DEPTHS}
            policy = [{k: v for k, v in value[4].items() if k != 'receipts'} for value in archives.values()]
            require(policy[0] == policy[1], 'Same first decision setup at both horizons')
            signals = {depth: depth_cells(t, depth, item, vintage, schedule)
                       for depth, item in archives.items()}
            rows = evaluate(signals, schedule, observations)
            name = f'i{ix}_{mode}'
            result[name] = dict(records=rows, summary=summarize(rows))
            for item in archives.values():
                bindings.update(item[-1])
            print('Checked #526', version, name, result[name]['summary']['complete'], flush=True)
    require(fingerprints(FILES) == stamp and bind(Path(p) for p in bindings) == bindings,
            'Unchanged code and original certificates')
    receipt = dict(id=526, version=version, cohort='neutral_offset_zero',
                   cases=result, sha256_lf=stamp, receipts=bindings)
    write_json(private_directory(destination) / 'audit.json', receipt)
    return receipt


def compare(dest):
    secure_code()
    dest = month.private(dest)
    a, b_version = (read(month.private(dest / k / 'audit.json')) for k in 'AB')
    require(a.pop('version') == 'A' and b_version.pop('version') == 'B' and a == b_version
            and a['id'] == 526 and a['cohort'] == 'neutral_offset_zero', 'Matching independent A/B editions')
    check_hashes(a, FILES)
    require(bind(Path(p) for p in a['receipts']) == a['receipts'], 'Same certified archives')
    require(list(a['cases']) == [f'i{i}_{mode}' for i in b.P['timings'] for mode in b.P['positions']],
            'All four neutral policy rules')
    schedule = pairs()
    for case in a['cases'].values():
        records = case['records']
        require(set(records) == set(schedule) and case['summary'] == summarize(records)
                and all(row['previous'] == schedule[d] for d, row in records.items()),
                'Exact paired denominator and calendar')
    return a


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for name in ('study', 'base', 'dest'):
        cli.add_argument('--' + name, type=Path, required=name == 'dest')
    cli.add_argument('--version', choices=('A', 'B'))
    args = cli.parse_args()
    if args.version:
        require(args.study and args.base, 'Authorized study and source archive required')
        run(**vars(args))
    else:
        require(args.study is None and args.base is None, 'Compare only the private A/B editions')
        value = compare(args.dest)
        print('Verified #526 paired receipts', len(value['cases']), flush=True)
