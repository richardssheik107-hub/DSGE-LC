"""#501. Paired #490 support and physical means from certified dated trees."""
import argparse
from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from . import delivery_news_score as news, delivery_parent as parent
from .record import ROOT, digest, finish, fingerprints, private_directory, read, require


DOC = ROOT / 'references/lc_evidence_delivery_support_20261226.json'
P = read(DOC)
DEPTH = P['depth']
FILES = list(dict.fromkeys([*parent.FILES, *news.FILES, DOC, Path(__file__).resolve()]))
REPORT = news.REPORT
ARRIVAL = news.arrival
ARMS = ('neutral', 'candidate')
METHODS = ('envelope', 'equal_weight')


def opening_calendar(study, version):
    calendar = {}
    for section, source in REPORT.SOURCES.items():
        dates = source.vintages(study, version)
        require(dates == source.vintages(study, 'B' if version == 'A' else 'A'),
                'Same opening vintages in both replicas')
        for date in source.DATES:
            item = dates[date]
            require(date not in calendar and item['date'] == date
                    and item['layer'] == int(date == news.DELAYED), 'Registered target layer')
            calendar[date] = dict(section=section, opening_month=item['month'], layer=item['layer'])
    return calendar


def neutral(base, version, policy, calendar):
    good, sources = {}, {}
    for section in REPORT.SOURCES:
        suffix = '' if section == 'book' else '\u540e\u6bb5'
        archive = base / ('\u4ea4\u4ed8\u6811' + suffix + 'A')
        folders = [base / ('\u4ea4\u4ed8\u590d\u6838' + suffix + v) for v in 'AB']
        key = (*policy, DEPTH)
        identity = REPORT.replicas(*folders, key)
        copies = [REPORT.record(folder, archive, *key) for folder in folders]
        receipt, (_, calendar_rows, branch_rows) = copies['AB'.index(version)]
        require(copies[0][0] == copies[1][0] and receipt['scope'] == section,
                'Matching neutral A/B receipts')
        dates = {date: item for date, item in calendar.items() if item['section'] == section}
        rows = [row for row in calendar_rows if int(row['shift']) == 0]
        require(len(rows) == len(dates) and {row['date'] for row in rows} == dates.keys(),
                'Full neutral calendar')
        accepted = set()
        for row in rows:
            date = row['date']
            meta = dates[date]
            require(row['balance'] == meta['opening_month'] and int(row['layer']) == meta['layer']
                    and row['status'] in ('accepted', 'failed'), 'Same neutral opening and layer')
            if row['status'] == 'accepted':
                accepted.add(date)
        branches = defaultdict(list)
        for row in branch_rows:
            if int(row['shift']) == 0:
                branches[row['date']].append(row)
        require(set(branches) == accepted, 'Accepted neutral dates only')
        for date, table in branches.items():
            news.inspect(table, date, False)
        good.update(branches)
        sources[section] = dict(**identity, index=receipt['index'],
                                branches=receipt['local_sha256']['branches.csv'])
    return good, sources


def scored_family(calendar, good, bad):
    """Check completeness and calendar identity. The caller verifies row provenance."""
    require(good.keys().isdisjoint(bad) and good.keys() | bad.keys() == calendar.keys(),
            'Every date has complete support or a counted shortfall')
    for date, table in good.items():
        meta = calendar[date]
        require(all(row['opening_month'] == meta['opening_month']
                    and int(row['layer']) == meta['layer'] for row in table), 'Same scored opening and layer')
        news.inspect(table, date, True)
    shared = {}
    for date, meta in calendar.items():
        width = 8 ** (meta['layer'] + 1)
        missing = bad.get(date, 0)
        require(type(missing) is int and ((date in good and missing == 0)
                or (width <= missing <= 8 * width and missing % width == 0)),
                'Shortfall measured in complete first-sign pairs')
        key = (meta['section'], meta['opening_month'])
        if key in shared:
            require(shared[key] == missing // width, 'Shared opening must have the same supported sign pairs')
        shared[key] = missing // width


def summaries():
    return {variant: {method: {test: dict(neutral_outside=0, candidate_outside=0, newly_inside=0,
                                          newly_outside=0, both_outside=0)
                               for test in parent.TESTS}
                      for method in METHODS}
            for variant in parent.VARIANTS}


def score_pair(truth, neutral_rows, candidate_rows, labels, bounds, means, counts):
    """The ratios and custody variants are identical to #490."""
    results = {}
    for arm, table in zip(ARMS, (neutral_rows, candidate_rows), strict=True):
        full, wide, _ = parent.model(table)
        mean = full.mean(axis=0)
        # For these affine custody endpoints the mean with fixed path weights
        # has the same feasible custody interval as the four averaged corners.
        custody = wide.reshape(len(parent.CUSTODY), len(full), len(parent.COORDS)).mean(axis=1)
        reports = {method: {} for method in METHODS}
        for variant in parent.VARIANTS:
            targets = truth[variant]
            wide_case = variant != 'point'
            mean_space = custody if wide_case else mean[None]
            mean_gap = parent.gap(mean[2], mean[2], targets[:, 1])
            means.append(dict(**labels, arm=arm, variant=variant,
                              **dict(zip(parent.COORDS, mean, strict=True)),
                              child_mean_vs_plan=float(mean_gap)))
            for method, source in zip(METHODS, (wide if wide_case else full, mean_space), strict=True):
                tests = {name: parent.hull(source[:, cols], targets[:, cols])
                         for name, cols in parent.TESTS.items()}
                reports[method][variant] = tests
                for name, bound in tests.items():
                    bounds.append(dict(**labels, arm=arm, variant=variant, method=method, test=name,
                                       children=len(full), model_vertices=len(source),
                                       observed_vertices=len(targets), excluded=bound['lower'] > parent.EPS,
                                       lower=bound['lower'], upper=bound['upper'],
                                       direction=json.dumps(bound['direction']),
                                       model_mix=json.dumps(bound['model_mix']),
                                       observed_mix=json.dumps(bound['observed_mix'])))
            for name in parent.TESTS:
                outer = reports['envelope'][variant][name]['lower']
                equal = reports['equal_weight'][variant][name]['upper']
                require(outer <= equal + parent.EPS, 'Equal-weight means lie in the outer support')
        for outcome in reports.values():
            parent.verify_nesting(outcome)
        results[arm] = reports

    for variant in parent.VARIANTS:
        for method in METHODS:
            for test in parent.TESTS:
                before, after = (results[arm][method][variant][test]['lower'] > parent.EPS for arm in ARMS)
                count = counts[variant][method][test]
                count['neutral_outside'] += int(before)
                count['candidate_outside'] += int(after)
                count['newly_inside'] += int(before and not after)
                count['newly_outside'] += int(after and not before)
                count['both_outside'] += int(before and after)


def compare(policy, calendar, truth, old, good, bad, status, bounds, means):
    label = REPORT.tag(*policy, DEPTH)
    scored_family(calendar, good, bad)
    result = {}
    for date, meta in calendar.items():
        section = meta['section']
        if section not in result:
            result[section] = dict(expected=0, neutral=0, candidate=0, paired=0, tests=summaries())
        window = result[section]
        old_ok, new_ok = date in old, date in good
        paired = old_ok and new_ok
        missing = bad.get(date, 0)
        expected = news.shape(date, True)[0] * parent.OUTCOMES
        labels = dict(policy=label, date=date, **meta)
        status.append(dict(**labels, neutral=old_ok, candidate=new_ok, paired=paired,
                           missing_compressed=missing, expected_compressed=expected,
                           missing_expanded=missing * news.shape(date, True)[1]))
        window['expected'] += 1
        window['neutral'] += int(old_ok)
        window['candidate'] += int(new_ok)
        window['paired'] += int(paired)
        if paired:
            score_pair(truth[date], old[date], good[date], labels, bounds, means, window['tests'])
    return result


def run(study, base, version, dest, *, family=489, archive=None, callback=None, inputs=()):
    """For #495, callback(ix, mode) must return a provenance-checked (good, bad)."""
    require(family in P['cohorts'] and version in ('A', 'B'), 'Registered suite and version')
    require((family == 489 and callback is None) or
            (family == 495 and callable(callback) and inputs and archive is None),
            'Use signed #489 archives or bind the trusted #495 callback inputs')
    bound_inputs = [Path(path).resolve() for path in inputs]
    if family == 489 and archive is None:
        bound_inputs.append(ARRIVAL.a.OUT)
    hashes = {str(path): digest(path) for path in bound_inputs}
    calendar = opening_calendar(study, version)
    truth = parent.observed(study, version)
    require(truth.keys() == calendar.keys(), 'One observed target per planned score date')
    receipt = news.arrival_receipt(base, archive) if family == 489 else None
    status, bounds, means = [], [], []
    scores, sources = {}, {}
    for policy in ARRIVAL.keys():
        old, source = neutral(base, version, policy, calendar)
        key = REPORT.tag(*policy, DEPTH)
        candidates = None
        if receipt is not None:
            candidates = [row for row in receipt['cases'] if (row['ix'], row['mode']) == policy]
            require(len(candidates) == 8 and len({row['setting'] for row in candidates}
                    | {value['actual_rule'] for value in source.values()}) == 1,
                    'Same signed neutral and first-innovation rule')
            good, bad = ARRIVAL.observations(base, version, *policy, report=receipt)
        else:
            good, bad = callback(*policy)
        sources[key] = dict(neutral=source, signed_first=candidates)
        scores[key] = compare(policy, calendar, truth, old, good, bad, status, bounds, means)
    require(hashes == {str(path): digest(path) for path in bound_inputs}, 'Input evidence changed during scoring')
    tables = {'status.csv': status}
    if bounds:
        tables.update({'bounds.csv': bounds, 'means.csv': means})
    result = dict(id=P['id'], family=family, version=version, depth=DEPTH, scores=scores,
                  sources=sources, input_sha256=hashes, sha256_lf=fingerprints(FILES))
    return finish(private_directory(dest), result, tables)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for name in ('study', 'base', 'dest'):
        cli.add_argument('--' + name, type=Path, required=True)
    cli.add_argument('--version', choices=('A', 'B'), required=True)
    cli.add_argument('--archive', type=Path, help='Verify the private #489 A/B receipts against this archive.')
    result = run(**vars(cli.parse_args()))
    print('Verified private paired support for', len(result['scores']), 'rules')
