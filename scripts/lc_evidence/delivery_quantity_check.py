"""#513 quantity checks on the exact private #504 predecessor ledger."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import delivery_checkpoint as checkpoint, delivery_previous_survey as survey
from . import delivery_prior_quantity as quantity, delivery_resource_check as resources
from .record import ROOT, check_hashes, digest, finish, fingerprints, private_directory, read, require, rows


old, cv = resources.old, checkpoint.cv
VARIANTS = survey.VARIANTS
CHAINS = ('', 'history_')
STAGES = quantity.STAGES
FINAL = ('compatible', 'ambiguous', 'contradicted')
TABLE = 'quantity.csv'
SURVEY_DIR = '\u5386\u53f2\u4e0a\u6708\u8c03\u67e5_513AB'


def private(path):
    path = path.resolve()
    require(not path.is_relative_to(ROOT), 'Keep private evidence outside the repository')
    return path


def files(family):
    return list(dict.fromkeys([*checkpoint.paths(family), *resources.FILES,
                               *survey.FILES, *quantity.FILES, Path(__file__).resolve()]))


def row_key(row):
    return int(row['ix']), row['mode'], row['month']


def upstream(dest, family, version):
    source = checkpoint.paths(family)
    paths = [private(dest / (task + version)) for task in ('budgets', 'resources')]
    before, after = paths
    original, ancestor = resources.ledger(before, family, version)
    receipt = read(after / 'audit.json')
    expected_inputs = [p.resolve().relative_to(ROOT).as_posix() for p in source]
    require(receipt['id'] == 504 and receipt['source'] == family and receipt['version'] == version
            and (after / receipt['antecedent_dir']).resolve() == before
            and receipt['antecedent_sha256'] == digest(before / 'audit.json')
            and receipt['original'] == ancestor['local_sha256'] and ancestor['inputs'] == expected_inputs
            and receipt['inputs'] == expected_inputs and set(receipt['local_sha256']) == {'resources.csv'},
            'Matching #504 and antecedent receipts for this family and version')
    check_hashes(receipt, [*resources.FILES, *source])
    signed = rows(after / 'resources.csv', receipt['local_sha256']['resources.csv'])
    require(tuple(row_key(z) for z in signed) == old.KEYS, 'All ordered #504 cases')
    binds = {}
    for task, path in zip(('budgets', 'resources'), paths, strict=True):
        file = path / 'binding.json'
        binding = read(file)
        check_hashes(binding, source)
        require((binding['task'], binding['family'], binding['version']) == (task, family, version)
                and binding['audit'] == digest(path / 'audit.json'), 'Unchanged checkpoint binding')
        binds[task] = dict(binding=digest(file), audit=binding['audit'])
    return original, dict(zip(old.KEYS, signed, strict=True)), binds


def survey_input(base, study=None):
    path = private(base / SURVEY_DIR / 'previous_survey.json')
    before = digest(path)
    document = read(path)
    require(document['id'] == 513 and document['depth'] == survey.DEPTH and
            set(document['months']) == set(old.MONTHS), 'Full certified opening survey')
    check_hashes(document, survey.FILES)
    if study is not None:
        require(document == survey.panel(study, base), 'The archived private survey matches its A/B sources')
    require(digest(path) == before, 'Unchanged private survey snapshot')
    return document['months'], dict(path=str(path), sha256=before)


def pack(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, default=lambda v: v.item())


def standalone_stock(t, x, accounting, observation, variant, result):
    """Test the stock ratio on every branch with a usable recovery of J and L."""
    bounds = observation['anchored_intervals'][variant].get('previous_stock')
    if bounds is None:
        return dict(reason='missing_stock', branches={})
    if not result['adjacent'] or not result['anchor_verified']:
        return dict(reason='unverified_anchor_or_calendar', branches={})
    tests = {}
    for name, candidate in accounting['branches'].items():
        if not all(k in candidate for k in ('prior_stock', 'due')):
            continue
        require(np.isfinite([x[0, 4], candidate['prior_stock'], candidate['due']]).all()
                and x[0, 4] > 0. and t.m.p.inventory_survival > 0., 'Finite standalone stock inputs')
        stock = quantity.physical(x[0, 4], candidate['prior_stock'], candidate['due'],
                                  t.m.e, t.m.p.inventory_survival, bounds)
        require(result['branches'][name]['stock_only_status'] == stock['stock_only_status'],
                'Standalone stock agrees with the candidate calculation')
        tests[name] = dict(**stock, resource_status=candidate['status'])
    return dict(reason='tested' if tests else 'no_recovered_stock_candidate', branches=tests)


def case(family, item, before, saved, observation):
    replay = resources.inspect(family, item, before)
    require({k: str(v) for k, v in replay.items()} == saved, 'Same original #504 accounting case')
    month = replay['month']
    missing = (observation['missing'] if observation is not None else
               dict.fromkeys(survey.COORDS, 'missing_survey_opening'))
    outcome = replay['outcome']
    output = dict(ix=replay['ix'], mode=replay['mode'], month=month, outcome=outcome,
                  detail=before['detail'], missing=pack(missing), evidence='')
    if outcome != 'complete' or observation is None:
        return output
    t, _, x, u = item[:4]
    accounting = json.loads(replay['evidence'])
    checks = {}
    for variant in VARIANTS:
        z = quantity.evaluate_row(t, x, u, accounting, month, observation, variant)
        stock = standalone_stock(t, x, accounting, observation, variant, z)
        checks[variant] = dict(check=z, standalone_stock=stock)
    output['evidence'] = pack(checks)
    return output


def collect(family, entries, before, ledger, observed):
    by_key = {}
    for item in entries:
        t, month = item[:2]
        key = t.ix, t.mode, month
        require(key in ledger and key not in by_key, 'One distinct opening per rule')
        by_key[key] = case(family, item, before[key], ledger[key], observed.get(month))
    require(set(by_key) == set(old.KEYS) and len(by_key) == 104, 'All 104 signed or missing openings')
    return [by_key[key] for key in old.KEYS]


def summary(table, before, ledger, observed):
    """Preserve tested denominators independently of upstream exclusion."""
    require(tuple(row_key(row) for row in table) == old.KEYS, 'Exact 104-case order and coverage')
    outcomes, missing = Counter(), {k: Counter() for k in survey.COORDS}
    by_variant = {v: dict(cases=0, stock_tested_cases=0, stock_tested_after_upstream_rejection=0,
                          stock_branches=Counter(), stock_cases_all_tested_contradicted=0,
                          stock_coverage=Counter(), strict=Counter(), relaxed=Counter(),
                          incremental=Counter()) for v in VARIANTS}
    for row in table:
        key = row_key(row)
        old_row, resource_row, observation = before[key], ledger[key], observed.get(row['month'])
        require(row['outcome'] == resource_row['outcome'] == old_row['outcome']
                and row['detail'] == old_row['detail'], 'Same missing-family or failure reason')
        outcomes[row['outcome']] += 1
        absent = (observation['missing'] if observation is not None else
                  dict.fromkeys(survey.COORDS, 'missing_survey_opening'))
        require(json.loads(row['missing']) == absent, 'Same missing survey inputs')
        for metric, why in absent.items():
            missing[metric][why] += 1
        tested = row['outcome'] == 'complete' and observation is not None
        require(bool(row['evidence']) == tested, 'Evidence only for complete openings with a survey row')
        if not tested:
            continue
        evidence = json.loads(row['evidence'])
        require(set(evidence) == set(VARIANTS), 'Complete rounding and stock tolerances')
        upstream_failed = any(old_row[k] == 'contradicted' for k in resources.SIGNED)
        upstream_failed |= any(old_row[k] == '1' for k in ('plan', 'portfolio'))
        original = json.loads(resource_row['evidence'])
        for variant, entry in evidence.items():
            z, stock = entry['check'], entry['standalone_stock']
            result = by_variant[variant]
            result['cases'] += 1
            available = {'prior_stock', 'due'}
            ready = {k for k, v in original['branches'].items() if available <= v.keys()}
            can_test = (z['anchor_verified'] and z['adjacent']
                        and 'previous_stock' in observation['anchored_intervals'][variant])
            require(set(stock['branches']) == (ready if can_test else set()), 'Entire mathematical stock subset')
            values = []
            for branch, stock_result in stock['branches'].items():
                flag = stock_result['stock_only_status']
                require(flag in FINAL and z['branches'][branch]['stock_only_status'] == flag
                        and stock_result['resource_status'] == original['branches'][branch]['status'],
                        'Matched standalone stock and resource outcomes')
                values.append(flag)
            result['stock_coverage'][stock['reason']] += 1
            result['stock_branches'].update(values)
            rejected = upstream_failed or original['status'] == 'contradicted'
            result['stock_tested_cases'] += int(bool(values))
            result['stock_tested_after_upstream_rejection'] += int(bool(values) and rejected)
            result['stock_cases_all_tested_contradicted'] += int(bool(values) and all(
                flag == 'contradicted' for flag in values))
            for scale, arm in [('strict', z), ('relaxed', z['relaxed'])]:
                require(arm['resource_status'] == original['status']
                        and arm['resource_history_status'] == original['history_status'],
                        'Same open and signed #504 unions')
                for prefix in CHAINS:
                    for stage in STAGES:
                        name = prefix + stage + 'status'
                        status = arm[name]
                        require(status in (*old.STATES, 'missing'), 'Known #513 status')
                        result[scale][name + ':' + status] += 1
                    if scale == 'strict':
                        conditions = resources.SIGNED if prefix else resources.BASE
                        eligible = (all(old_row[k] == 'compatible' for k in conditions)
                                    and all(old_row[k] == '0' for k in ('plan', 'portfolio')))
                        prior = original[prefix + 'status']
                        for stage in STAGES:
                            name = prefix + stage + 'status'
                            result['incremental'][name + ':eligible'] += int(eligible and prior == 'compatible')
                            result['incremental'][name + ':added_exclusions'] += int(
                                eligible and prior == 'compatible' and arm[name] == 'contradicted')
                            prior = arm[name]
    return dict(n=len(table), outcomes=outcomes, missing_observations=missing, variants=by_variant)


def run(study, base, dest, family, version, archive=None):
    require(version in ('A', 'B') and (family == 489 and archive is None
            or family == 495 and archive is not None), 'Correct signed family and archive')
    dest = private(dest)
    folder = private(dest / ('quantity' + version))
    if archive is not None:
        private(archive)
    before, ledger, binding = upstream(dest, family, version)
    observed, source = survey_input(base, study)
    stamp = fingerprints(files(family))
    entries = cv.families(study, base, archive, version, family)
    table = collect(family, entries, before, ledger, observed)
    summary(table, before, ledger, observed)
    require(digest(Path(source['path'])) == source['sha256'] and
            fingerprints(files(family)) == stamp and upstream(dest, family, version)[2] == binding,
            'Inputs unchanged during private replay')
    log = dict(id=513, source=family, version=version, binding=binding, survey=source, sha256_lf=stamp)
    return finish(private_directory(folder), log, {TABLE: table})


def compare(dest, family):
    dest = private(dest)
    files(family)
    budgets = tuple(private(dest / ('budgets' + v)) for v in 'AB')
    records = tuple(private(dest / ('resources' + v)) for v in 'AB')
    status = resources.compare(*records, antecedent_dirs=budgets)
    require(status['source'] == family, 'Same resource family')
    replays = []
    for version in 'AB':
        folder = private(dest / ('quantity' + version))
        audit = read(folder / 'audit.json')
        check_hashes(audit, files(family))
        before, ledger, binding = upstream(dest, family, version)
        require((audit['id'], audit['source'], audit['version'], audit['binding']) ==
                (513, family, version, binding) and set(audit['local_sha256']) == {TABLE},
                'Identical run inputs and distinct A/B labels')
        path = private(Path(audit['survey']['path']))
        observed, pinned = survey_input(path.parent.parent)
        require(audit['survey'] == pinned, 'Identical private survey inputs')
        table = rows(folder / TABLE, audit['local_sha256'][TABLE])
        replays.append((table, pinned, summary(table, before, ledger, observed)))
    require(replays[0] == replays[1], 'A/B agree on all cases and missing reasons')
    return dict(id=513, source=family, replicas_match=True, **replays[0][2])


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--family', type=int, choices=(489, 495), required=True)
    cli.add_argument('--dest', type=Path, required=True)
    cli.add_argument('--version', choices=('A', 'B'))
    for name in ('study', 'base', 'archive'):
        cli.add_argument('--' + name, type=Path)
    args = cli.parse_args()
    if args.version:
        require(args.study and args.base, 'Supply the authorized study and base for replay')
        run(args.study, args.base, args.dest, args.family, args.version, args.archive)
        print('Private quantity replay complete', args.family, args.version, flush=True)
    else:
        require(not (args.study or args.base or args.archive), 'Comparison uses the saved receipts')
        result = compare(args.dest, args.family)
        print(json.dumps(result, allow_nan=False, indent=2))
