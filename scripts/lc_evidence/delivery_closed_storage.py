"""#529. Compare the accepted closed and open inventory Euler terms."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

from .record import ROOT, check_hashes, digest, finish, fingerprints, private_directory, read, require, rows

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np

from . import delivery_storage_terms as storage


REG = ROOT/'references/lc_evidence_delivery_closed_storage_20261226.json'
LAYERS = tuple(f'ordinary_layer_{layer}' for layer in range(4))
PAIRED = ('paired_reset', 'paired_inherited')


def signed_gate(closure, inheritance, base, archive, inherited):
    public = closure.validate()
    require(all((inherited/version/'audit.json').is_file() for version in 'AB'),
            '#529 needs both accepted #523 editions for family 495')
    receipt = inheritance.compare(inherited, 495)
    require(closure.certify(base, archive, publish=False) == public,
            '#529 needs independently verified #495 replicas bound to the sealed archive')
    return public, receipt['cases']


def windows(dates):
    ordinary = [d for d in dates if d != storage.DELAYED]
    paired = list(storage.calendar(dates))
    return {'main': dates, **dict.fromkeys(LAYERS, ordinary), **dict.fromkeys(PAIRED, paired)}


def open_ledger(folder, source, schedule, settings):
    receipt = read(folder/'audit.json')
    require((receipt['id'], receipt['family']) == (527, 489), 'Signed #527 open comparator')
    check_hashes(receipt, [storage.REG, Path(storage.__file__), *source.FILES, source.a.OUT])
    ledger = {}
    for row in rows(folder/'monthly.csv', receipt['local_sha256']['monthly.csv']):
        key = row['window'], row['month'], row['setting']
        require(key not in ledger, 'One #527 row per comparison cell')
        levels = {k: float(row[k]) for k in storage.VARIABLES}
        require(all(np.isfinite(v) for v in levels.values()), 'Finite #527 comparator')
        ledger[key] = dict(values=levels, **{k: int(row[k]) for k in
                           ('nodes', 'corners', 'positive_multipliers')})
    require(set(ledger) == {(w, d, s) for w, ds in schedule.items() for d in ds for s in settings},
            '#527 has the exact registered comparison frame')
    return ledger


def frozen(closure, folder, t, opening, item, entry, stamp):
    path = folder/opening
    note = read(path/'audit.json')
    require(entry['audit'] == digest(path/'audit.json') and entry['dates'] == item['dates'] and
            all(note[k] == stamp[k] for k in stamp) and note['month'] == opening and
            note.get('artifact') == entry['artifact'] and note['passed'] == entry['passed'] and
            note['cause'] == entry['cause'] and note['cause'] in closure.CAUSES and
            note['passed'] == (note['cause'] == 'accepted'), 'Frozen attempt and original cause')
    if not note['passed']:
        return None, None, note['cause']
    require(note['check']['passed'] and digest(path/'solution.npz') == entry['artifact'],
            'Only an approved full-depth decision witness')
    with np.load(path/'solution.npz', allow_pickle=False) as saved:
        x, v = ([saved[f'{key}{j}'] for j in range(closure.D+1)] for key in ('x', 'v'))
    require(closure.D == 4 and all(a.shape == (8**(j+1), t.ns) and u.shape == (8**(j+1), t.nu)
            for j, (a, u) in enumerate(zip(x, v, strict=True))), 'Original compressed roots and depth')
    closure.sol.all_signs(t, item['amount'], x[0])
    return x, v, note['cause']


def recover(closure, inheritance, study, base, archive, cert, ix, mode, dates):
    a, b = (closure.observations(base, version, ix, mode) for version in 'AB')
    require(a == b, 'Both signed #495 branch exports agree')
    good, bad = a
    t, info, _, _, stamp = closure.sol.inputs(study, base, 'A', ix, mode)
    folder = closure.b.group(archive, ix, mode, closure.D)
    require(digest(folder/'index.json') == cert['index'], 'Exact certified closure archive')
    index = read(folder/'index.json')
    entries = {r['month']: r for r in index['events']}
    require(set(entries) == set(info) and len(entries) == len(index['events']),
            'Full opening support including failures')
    rule, anchor = storage.stock_rule(t)
    recovered, causes = {}, {}
    for opening, item in info.items():
        targets = [d for d in item['dates'] if d in dates]
        if not targets:
            continue
        x, v, cause = frozen(closure, folder, t, opening, item, entries[opening], stamp)
        signed = {}
        for d in targets:
            layer = 2 if d == storage.DELAYED else 1
            require(d not in causes and inheritance.advance(opening, layer+1) == d and
                    (d in good) == (x is not None) and (d in bad) == (x is None),
                    'Same accepted date, opening and original #495 state support')
            causes[d] = cause
            if d in good:
                require(len(good[d]) == 8**(layer+1) and all(
                    row['opening_month'] == opening and int(row['layer']) == layer-1
                    and (int(row['parent']), int(row['branch'])) == divmod(n, 8)
                    for n, row in enumerate(good[d])), 'Signed full branch identities')
                signed[layer] = [(row, n) for n, row in enumerate(good[d])]
        if x is not None:
            blocks = [storage.merge([block]) for block in
                      storage.euler_series(t, rule, anchor, x, v, signed)]
            for d in targets:
                recovered[d] = blocks
    require(set(causes) == set(dates), 'Every requested month has an accepted ledger row or failure')
    return recovered, causes


def inherited_arm(expected, label, layer, row, cause):
    if row is None:
        require(expected[label] is None and expected[label+'_missing'] == cause,
                'Same #523 failed arm and original #495 cause')
        return
    old = expected[label]
    require(old is not None and old['layer'] == layer and expected[label+'_missing'] is None
            and old['outputs']['primary']['branches'] == row['nodes']
            and abs(old['outputs']['primary']['mean'][2]-row['log_physical']) <= storage.LINK,
            'Same #523 arm, layer and physical stock change')


def classify(dates, recovered, causes, expected):
    accepted, eligibility = {}, []

    def put(window, date, source, layer, companion=None):
        cause = causes[source]
        other = causes[companion] if companion else None
        available = cause == 'accepted' and other in (None, 'accepted')
        eligibility.append(dict(window=window, month=date, source_target=source, layer=layer,
                                cause=cause, companion_cause=other, accepted_for_comparison=available))
        if available:
            accepted[window, date] = recovered[source][layer]

    for d in dates:
        put('main', d, d, 2 if d == storage.DELAYED else 1)
        if d != storage.DELAYED:
            for layer, w in enumerate(LAYERS):
                put(w, d, d, layer)
    for d, prev in storage.calendar(dates).items():
        original = expected[d]
        require((original['previous'], original['kind']) == (prev, 'ordinary'), 'Signed ordinary pair')
        for label, source, layer, companion in [('reset', d, 1, prev), ('inherited', prev, 2, d)]:
            row = recovered[source][layer] if source in recovered else None
            inherited_arm(original, label, layer, row, causes[source])
            put('paired_'+label, d, source, layer, companion)
    return accepted, eligibility


def matched(window, dates, settings, closed, opened):
    comparable = [d for d in dates if all((window, d, s) in closed for s in settings)]
    if not comparable:
        return dict(requested_months=len(dates), matched_months=0, estimates=None)
    keys = [(window, d, s) for d in comparable for s in settings]
    require(all(closed[k]['nodes'] == opened[k]['nodes'] for k in keys), 'Same compressed support size')
    closed_summary = storage.aggregate([(d, closed[window, d, s]) for d in comparable for s in settings])
    means = {name: [sum(opened[window, d, s]['values'][name] for s in settings)/len(settings)
                    for d in comparable] for name in storage.VARIABLES}
    avg = {name: sum(x)/len(x) for name, x in means.items()}
    require(abs(sum(avg[k] for k in storage.TERMS)-avg['flexible']) <= storage.ACCOUNT,
            'Exact #527 matched-window decomposition')
    open_summary = dict(mean_by_anchor_output=avg,
                        direction={k: storage.direction(v) for k, v in avg.items()},
                        monthly_directions={k: dict(Counter(map(storage.direction, v)))
                                            for k, v in means.items()},
                        **{name: sum(opened[k][name] for k in keys)
                           for name in ('nodes', 'corners', 'positive_multipliers')})
    change = {name: a-avg[name]
              for name, a in closed_summary['mean_by_anchor_output'].items()}
    require(abs(sum(change[k] for k in storage.TERMS)-change['flexible']) <= storage.ACCOUNT,
            'Additive difference between the two signed accounts')
    return dict(requested_months=len(dates), matched_months=len(comparable), dates=comparable,
                estimates={'489': open_summary, '495': closed_summary}, closed_minus_open=change)


def run(study, base, archive, inherited, open_report, dest):
    storage.require_private(base, dest)
    private = (study, archive, inherited, open_report)
    require(all(not p.resolve().is_relative_to(ROOT) for p in private) and
            all(not dest.resolve().is_relative_to(p.resolve()) and
                not p.resolve().is_relative_to(dest.resolve()) for p in private[1:]),
            'Private inputs and disjoint output')
    require(not dest.exists() or not any(dest.iterdir()), 'Use a fresh output directory')

    from . import delivery_closure_verify as closure, delivery_inherited_month as inheritance

    registration = read(REG)
    require(registration['id'] == 529, 'Registered comparison')
    certificate, signed = signed_gate(closure, inheritance, base, archive, inherited)
    provenance = [*closure.FILES, *inheritance.evidence_files(495), storage.REG,
                  Path(storage.__file__), REG, Path(__file__)]
    proofs = {'open': open_report/'audit.json',
              **{'inherited_'+v: inherited/v/'audit.json' for v in 'AB'}}
    inputs = {name: digest(path) for name, path in proofs.items()}
    hashes = fingerprints(provenance)
    dates = closure.b.DATES
    schedule = windows(dates)
    keys = closure.r.keys()
    settings = [f'i{ix}_{mode}' for ix, mode in keys]
    opened = open_ledger(open_report, closure.r, schedule, settings)
    closed, support = {}, []
    for (ix, mode), setting, cert in zip(keys, settings, certificate['cases'], strict=True):
        recovered, causes = recover(closure, inheritance, study, base, archive, cert, ix, mode, dates)
        permitted, ledger = classify(dates, recovered, causes, signed[setting]['dates'])
        closed.update({(w, d, setting): row for (w, d), row in permitted.items()})
        support.extend(dict(setting=setting, **row) for row in ledger)
        print('Checked #529', setting, dict(Counter(causes.values())), flush=True)
    common = {w: matched(w, ds, settings, closed, opened) for w, ds in schedule.items()}
    per_setting = {s: {w: matched(w, ds, [s], closed, opened) for w, ds in schedule.items()}
                   for s in settings}
    require(hashes == fingerprints(provenance) and
            inputs == {name: digest(path) for name, path in proofs.items()}, 'Inputs are unchanged')
    table = [dict(window=w, month=d, setting=s, nodes=row['nodes'], corners=row['corners'],
                  positive_multipliers=row['positive_multipliers'], log_physical=row['log_physical'],
                  **row['values'], **{'raw_'+k: v for k, v in row['raw'].items()})
             for (w, d, s), row in closed.items()]
    output = {'support.csv': support}
    if table:
        output['monthly.csv'] = table
    finish(private_directory(dest), dict(id=529, version=registration['version'], families=[489, 495],
                                        common=common, per_setting=per_setting, input_receipts=inputs,
                                        sha256_lf=hashes), output)
    return {w: item['matched_months'] for w, item in common.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('study', 'base', 'archive', 'inherited', 'open-report', 'dest'):
        parser.add_argument('--'+key, type=Path, required=True)
    print(json.dumps(run(**vars(parser.parse_args())), ensure_ascii=False))


if __name__ == '__main__':
    main()
