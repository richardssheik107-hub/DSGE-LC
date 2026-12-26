"""#523. Single-date direction checks after one unrestarted predecessor."""

import argparse
from collections import Counter
from datetime import date, timedelta
from itertools import product
from pathlib import Path

import numpy as np

from . import delivery_sequences as sequences, delivery_signs as directions
from .record import ROOT, check_hashes, digest, fingerprints, private_directory, read, require, write_json


cv, r, news, join = sequences.cv, sequences.r, sequences.news, sequences.join
DAYS = tuple(sequences.DAYS)
SIDES = ('down', 'tie', 'up')
KEYS = ('spot', 'output', 'stock', 'basis')
GROUPS = dict(zip(KEYS, ((0,), (1,), (2,), (3,)), strict=True))
GROUPS.update(price_output=(0, 1), price_stock=(0, 2), joint=(0, 1, 2, 3))
OUTPUTS = ('primary', 'steel')
KINDS = ('ordinary', 'same_opening', 'delayed_jump', 'previous_not_registered')
REG = ROOT / 'references/lc_evidence_delivery_inherited_month_20261226.json'
FILES = list(dict.fromkeys([*sequences.inputs(489), *directions.inputs(489), REG, Path(__file__).resolve()]))


def private(path):
    resolved = path.resolve()
    require(not resolved.is_relative_to(ROOT), 'Use authorized private paths')
    return resolved


def predecessor(month):
    return (date.fromisoformat(month + '-01') - timedelta(days=1)).isoformat()[:7]


def targets():
    out = {}
    for current in DAYS:
        pred = predecessor(current)
        kind = ('previous_not_registered' if pred not in DAYS else
                'same_opening' if current == news.DELAYED else
                'delayed_jump' if pred == news.DELAYED else 'ordinary')
        out[current] = dict(previous=pred, kind=kind)
    require(Counter(x['kind'] for x in out.values()) ==
            {'ordinary': 18, 'same_opening': 1, 'delayed_jump': 1, 'previous_not_registered': 2},
            'Registered predecessor calendar')
    require(sequences.DEAD == directions.DEAD, 'Same direction dead band')
    return out


def advance(month, steps):
    year, m = map(int, month.split('-'))
    year, m = divmod(year * 12 + m - 1 + steps, 12)
    return f'{year:04}-{m + 1:02}'


def expected(actual, month, scope):
    return np.asarray([actual[month][k] for k in ('spot', scope, 'stock', 'basis')])


def comparison(y, observed):
    y, observed = np.asarray(y, dtype=float), np.asarray(observed, dtype=float)
    require(y.ndim == 2 and len(y) > 0 and y.shape[1] == 4 and observed.shape == (4,),
            'Nonempty four-direction support and one set of observations')
    flags, target = sequences.signs(y), sequences.signs(observed)
    mean = y.mean(axis=0)
    mean_flags = sequences.signs(mean)
    matched = flags == target
    points = mean_flags == target
    mass = {k: float(matched[:, a].all(1).mean()) for k, a in GROUPS.items()}
    return dict(branches=len(y), mean=mean.tolist(),
                mean_direction={k: SIDES[s + 1] for k, s in zip(KEYS, mean_flags, strict=True)},
                observed_direction={k: SIDES[s + 1] for k, s in zip(KEYS, target, strict=True)},
                support={k: bool(matched[:, a].all(1).any()) for k, a in GROUPS.items()},
                support_mass=mass, mean_match={k: bool(points[list(a)].all()) for k, a in GROUPS.items()},
                destocking=float((flags[:, 2] < 0).mean()))


def arm(record, step, actual, current):
    if record is None:
        return None
    return dict(opening=record['opening'], layer=record['layer'] + step + 1,
                outputs={scope: comparison(record['changes'][step], expected(actual, current, scope))
                         for scope in OUTPUTS})


def check_original(d, reset, actual, original_sign, original_path):
    mean = np.asarray(original_sign['mean'])
    cv.rr.close(reset[0].mean(0), mean, 1.e-11)
    cv.rr.close(directions.direction(reset[0]), original_sign['directions'], 1.e-11)
    window = original_path['calendar']['1']
    for scope in OUTPUTS:
        check = sequences.evaluate(reset[:1], [expected(actual, d, scope)], reset[:1])
        require(check == window[scope]['individual'][d], 'Same one-date signed path counts')


def check_overlap(kind, earlier, current, reused):
    if earlier is None or current is None:
        return
    distance = {'ordinary': 1, 'same_opening': 0, 'delayed_jump': 2}[kind]
    require(advance(earlier['opening'], distance) == current['opening'],
            'Same calendar and distinct dated reset when required')
    if kind == 'same_opening':
        require(earlier['layer'] + 1 == current['layer'] and
                np.array_equal(earlier['changes'][1], current['changes'][0]),
                'Identical source and same path in the delayed overlap')
    else:
        require(earlier['layer'] == int(kind == 'delayed_jump') and current['layer'] == 0,
                'Independent reset or delayed jump kept in its registered stratum')
    require(reused['layer'] < 4, 'No terminal decisions')


def analyze(series, missing, actual, original_path, schedule):
    ledger = {}
    for current, entry in schedule.items():
        kind, pred = entry['kind'], entry['previous']
        current_source, earlier = series.get(current), series.get(pred)
        if kind == 'previous_not_registered':
            require(earlier is None, 'No bridge across missing observations')
        now = arm(current_source, 0, actual, current)
        reused = arm(earlier, 1, actual, current)
        if earlier is not None and current_source is not None:
            check_overlap(kind, earlier, current_source, reused)
            for scope in OUTPUTS:
                check = sequences.evaluate(
                    earlier['changes'], [expected(actual, d, scope) for d in (pred, current)],
                    [earlier['changes'][0], current_source['changes'][0]])
                require(check == original_path['calendar']['2'][scope]['individual'][pred],
                        'Exact #514 same-tree sequence and reset counts')
        ledger[current] = dict(**entry, reset=now, inherited=reused,
                               reset_missing=None if now else missing[current],
                               inherited_missing=(None if reused else 'previous_target_not_registered'
                                   if kind == 'previous_not_registered' else missing[pred]))
    return ledger


def collect_arm(values):
    def histogram(left, right):
        a = Counter((z['mean_direction'][left], z['mean_direction'][right]) for z in values)
        return {p + '_' + q: a[p, q] for p, q in product(SIDES, repeat=2)}

    return dict(
        mean_directions={k: {s: sum(z['mean_direction'][k] == s for z in values) for s in SIDES}
                         for k in KEYS},
        mean_price_output=histogram('spot', 'output'), mean_price_stock=histogram('spot', 'stock'),
        support={k: sum(z['support'][k] for z in values) for k in GROUPS},
        mean_same_as_actual={k: sum(z['mean_match'][k] for z in values) for k in GROUPS},
        mean_support_mass={k: float(np.mean([z['support_mass'][k] for z in values])) if values else None
                           for k in GROUPS},
        unconditional_destocking=float(np.mean([z['destocking'] for z in values])) if values else None,
    )


def summarize(ledger):
    strata = {}
    for kind in KINDS:
        cases = [row for row in ledger.values() if row['kind'] == kind]
        pairs = [row for row in cases if row['reset'] is not None and row['inherited'] is not None]
        result = dict(registered=len(cases), paired=len(pairs),
                      reset_missing=Counter(row['reset_missing'] for row in cases if row['reset_missing']),
                      inherited_missing=Counter(row['inherited_missing'] for row in cases if row['inherited_missing']))
        result['outputs'] = {}
        for scope in OUTPUTS:
            left, right = ([z[arm]['outputs'][scope] for z in pairs] for arm in ('reset', 'inherited'))
            transitions = {}
            for k in GROUPS:
                c = Counter((a['support'][k], b['support'][k]) for a, b in zip(left, right, strict=True))
                transitions[k] = dict(both=c[True, True], reset_only=c[True, False],
                                      inherited_only=c[False, True], neither=c[False, False])
            result['outputs'][scope] = dict(reset=collect_arm(left), inherited=collect_arm(right),
                                           branch_support_transition=transitions)
        strata[kind] = result
    return strata


def evidence_files(family):
    require(family in (489, 495), 'Registered signed source')
    return FILES + ([cv.c.OUT] if family == 495 else [])


def signed_paths(base, family, signs, sequence):
    suffix = str(family) + ('a' if family == 489 else '')
    return tuple(private(p) for p in (signs or base / ('\u8054\u5408510\u7ec4' + suffix),
                                       sequence or base / ('\u8054\u5408514\u7ec4' + suffix)))


def bound_receipts(paths):
    return {name: {v: digest(private(folder / v / 'audit.json')) for v in 'AB'}
            for name, folder in zip(('510', '514'), paths, strict=True)}


def load(t, info, src, indices, stamp, family, archive, candidate, good, bad,
         signed_means, signed_steps, actual, schedule):
    series, missing = {}, {}
    donors = {entry['previous'] for entry in schedule.values() if entry['kind'] != 'previous_not_registered'}
    for month, item in info.items():
        dates = set(item['dates']) & schedule.keys()
        if not dates:
            continue
        x, v, why = join.identify(t, month, item, candidate, family, archive, src, indices, stamp)
        for d in sorted(dates):
            require(d not in series and d not in missing and (d in good) == (x is not None)
                    and (d in bad) == (x is None), 'Unique signed availability')
            if x is None:
                require(d in signed_means['missing'] and signed_steps['failed'][d] == why,
                        'Same certified missing date and reason')
                missing[d] = why
                continue
            layer = int(d == news.DELAYED)
            require(advance(month, layer + 2) == d and
                    all(row['opening_month'] == month and int(row['layer']) == layer for row in good[d]),
                    'Same actual dated opening and layer')
            depth = 2 if d in donors else 1
            changes = sequences.branches(t, x, v, d, good[d], depth)
            check_original(d, changes, actual, signed_means['series'][d], signed_steps)
            series[d] = dict(opening=month, layer=layer, changes=changes)
        del x, v
    require(set(series) | set(missing) == set(DAYS), 'Retain every model date')
    return series, missing


def run(study, base, dest, family, version, archive=None, signs=None, sequences_dir=None):
    require(version in ('A', 'B') and (archive is None) == (family == 489), 'Separate certified editions')
    study, base, dest = private(study), private(base), private(dest)
    destination = private(dest / version)
    require(not destination.exists(), 'Use a fresh private edition path')
    if archive is not None:
        archive = private(archive)
    require(read(REG)['id'] == 523, 'Registered inheritance comparison')
    paths = signed_paths(base, family, signs, sequences_dir)
    upstream = bound_receipts(paths)
    old_signs = directions.validated(paths[0], family)
    old_paths = sequences.validate(paths[1], family)
    stamp = fingerprints(evidence_files(family))
    actual = news.market.panel(study, version)
    schedule = targets()
    cert = r.validate() if family == 489 else cv.validate()
    result = {}
    for ix, mode in r.keys():
        name = f'i{ix}_{mode}'
        t, info, source, indices, initial = cv.sol.inputs(study, base, version, ix, mode)
        if family == 489:
            good, bad = r.observations(base, version, ix, mode, cert)
            candidate = None
        else:
            good, bad = cv.observations(base, version, ix, mode)
            candidate, = [row for row in cert['cases'] if (row['ix'], row['mode']) == (ix, mode)]
        series, missing = load(t, info, source, indices, initial, family, archive, candidate,
                               good, bad, old_signs['cases'][name], old_paths['cases'][name],
                               actual, schedule)
        rows = analyze(series, missing, actual, old_paths['cases'][name], schedule)
        result[name] = dict(dates=rows, summary=summarize(rows))
        print('Checked #523', family, version, name, len(series), flush=True)
    require(bound_receipts(paths) == upstream and fingerprints(evidence_files(family)) == stamp,
            'Unchanged signed source evidence')
    receipt = dict(id=523, family=family, version=version, sha256_lf=stamp, inputs=upstream,
                   signed_paths=[str(p) for p in paths], cases=result)
    write_json(private_directory(destination) / 'audit.json', receipt)
    return receipt


def compare(dest, family):
    dest = private(dest)
    a, b = (read(private(dest / v / 'audit.json')) for v in 'AB')
    require(a.pop('version') == 'A' and b.pop('version') == 'B' and a == b
            and (a['id'], a['family']) == (523, family), 'Identical complete A/B comparison')
    check_hashes(a, evidence_files(family))
    require(a['inputs'] == bound_receipts([private(Path(p)) for p in a['signed_paths']]),
            'Exact original signed priors')
    require(list(a['cases']) == [f'i{i}_{m}' for i, m in r.keys()], 'All four regimes')
    schedule = targets()
    for case in a['cases'].values():
        require(set(case['dates']) == set(schedule) and
                all((row['previous'], row['kind']) == (schedule[d]['previous'], schedule[d]['kind'])
                    for d, row in case['dates'].items())
                and case['summary'] == summarize(case['dates']), 'Original calendar and denominators')
    return a


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for name in ('study', 'base', 'dest', 'archive', 'signs', 'sequences-dir'):
        cli.add_argument('--' + name, type=Path, required=name == 'dest')
    cli.add_argument('--family', type=int, choices=(489, 495), required=True)
    cli.add_argument('--version', choices=('A', 'B'))
    args = cli.parse_args()
    if args.version:
        require(args.study and args.base, 'Supply the licensed study and signed base')
        run(**vars(args))
    else:
        require(not any((args.study, args.base, args.archive, args.signs, args.sequences_dir)),
                'Use the saved private comparison')
        z = compare(args.dest, args.family)
        print('Verified #523 paired receipts', len(z['cases']), flush=True)
