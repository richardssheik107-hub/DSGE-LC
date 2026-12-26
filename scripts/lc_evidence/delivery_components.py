"""#517: signed inventory changes, with equal date weights for both tree families."""

import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path

from .record import ROOT, digest, fingerprints, finish, months, private_directory, read, require, rows


REG = ROOT / 'references/lc_evidence_delivery_components_20261226.json'
BOOK = ROOT / 'references/lc_evidence_delivery_book_20261226.json'
FILES = [REG, BOOK, Path(__file__).resolve()]
DESIGN = read(BOOK)
DATES = [date for date in months(*DESIGN['months']) if date != DESIGN['exclude']]
SETTINGS = list(product(DESIGN['timings'], DESIGN['positions']))
DELAYED = '2026-03'
PARTS = dict(saleable='inv', earmarked='earmarked', client='client')
STOCKS = ('physical', 'own', *PARTS)
DIRECTIONS = ('down', 'flat', 'up')
IDENTITY_TOL = F('1e-10')
ZERO_TOL = F('1e-8')


def direction(value):
    return 'down' if value < -IDENTITY_TOL else 'up' if value > IDENTITY_TOL else 'flat'


def positions(row, side):
    levels = {name: F(row[side+'_'+key]) for name, key in PARTS.items()}
    require(levels['saleable'] >= -ZERO_TOL and min(levels['earmarked'], levels['client']) >= -IDENTITY_TOL,
            'Nonnegative stock up to original tolerance')
    levels['own'] = levels['saleable']+levels['earmarked']
    levels['physical'] = levels['own']+levels['client']
    reported = F(row[side+'_physical'])
    require(reported > 0 and abs(reported-levels['physical']) <= IDENTITY_TOL, 'Physical stock identity')
    return levels, reported


def branch_change(row):
    prior, p_report = positions(row, 'p')
    child, c_report = positions(row, 'c')
    changes = {name: child[name]-prior[name] for name in STOCKS}
    error = abs(c_report-p_report-changes['physical'])
    require(changes['physical'] == sum(changes[k] for k in PARTS) and error <= IDENTITY_TOL,
            'Exact inventory aggregation and signed change')
    return changes, prior['saleable'], child['saleable'], error


def mean(block):
    require(len(block) > 0, 'At least one accepted observation')
    return {k: sum(row[k] for row in block)/len(block) for k in STOCKS}


def zero_counts(values, multiplicity):
    exact = sum(x == 0 for x in values)
    bound = sum(abs(x) <= ZERO_TOL for x in values)
    return Counter(compressed=len(values), exact_zero=exact, at_boundary=bound,
                   expanded=len(values)*multiplicity, expanded_exact_zero=exact*multiplicity,
                   expanded_at_boundary=bound*multiplicity)


def main_summary(date_means, dates):
    """Each row is already the equal-setting mean for one target month."""
    if set(date_means) != set(dates):
        return None
    average = mean([date_means[date] for date in dates])
    require(average['physical'] == sum(average[k] for k in PARTS), 'Exact full-window accounting')
    net_decline = -average['physical']
    shares = None
    if net_decline > IDENTITY_TOL:
        exact = {name: -100*average[name]/net_decline for name in PARTS}
        require(sum(exact.values()) == 100, 'Signed contributions sum to the net decline')
        shares = {name: round(float(value), 6) for name, value in exact.items()}
    counts = {name: Counter(direction(row[name]) for row in date_means.values()) for name in STOCKS}
    return dict(months=len(dates), mean_direction={name: direction(value) for name, value in average.items()},
                monthly_direction={name: {s: counts[name][s] for s in DIRECTIONS} for name in STOCKS},
                signed_net_decline_share_percent=shares)


def replicas(a, b):
    require(a == b, 'A/B must retain identical support and branch exports')
    return a


def arrival(base):
    from . import delivery_arrival_verify as source

    certificate = source.validate()
    for ix, mode in SETTINGS:
        a, b = (source.observations(base, version, ix, mode, report=certificate) for version in 'AB')
        yield (ix, mode), replicas(a, b)


def closure(base):
    from . import delivery_closure_verify as source

    signed = {}
    for ix, mode in SETTINGS:
        a, b = (source.read_version(base, version, ix, mode) for version in 'AB')
        signed[ix, mode] = replicas(a, b)
    report = dict(id=495, scope='partial_slack', sha256_lf=fingerprints(source.FILES),
                  cases=[{k: v for k, v in note.items() if k != 'sha256_lf'} for note in signed.values()])
    source.validate(report)
    if source.c.OUT.is_file():
        require(report == source.validate(), 'Closed replicas match the published certificate')
    for ix, mode in SETTINGS:
        note = signed[ix, mode]
        good = {}
        if note['rows']:
            path = source.path(base, 'A', ix, mode)
            branch_rows = rows(path/'states.csv', note['local_sha256']['states.csv'])
            require(len(branch_rows) == note['rows'], 'Closed signed row count')
            for row in branch_rows:
                good.setdefault(row['date'], []).append(row)
        require(len(good) == note['dates'] and ('2026-02' in good) == (DELAYED in good),
                'Closed signed date coverage and common December balance')
        bad = {date: (512 if date == DELAYED else 64) for date in DATES if date not in good}
        yield (ix, mode), (good, bad)


def accepted_group(branches, date):
    width = 8 if date == DELAYED else 1
    order = [(int(row['parent']), int(row['branch'])) for row in branches]
    require(order == list(product(range(8*width), range(8))) and all(
        int(row['layer']) == (date == DELAYED) and int(row['root_pair']) == int(row['parent'])//width
        and row['date'] == date for row in branches), 'Complete same-date sign families')
    return 8 if date == DELAYED else 4


def summarize(families):
    by_date = {d: [] for d in DATES}
    groups, support, stored = {}, [], []
    zero = {side: Counter() for side in ('parent', 'child')}
    identity_error = F(0)
    for (ix, mode), (available, missing) in families:
        group = f'i{ix}_{mode}'
        require(group not in groups, 'Unique model setting')
        date_records = []
        for date in DATES:
            expected = 512 if date == DELAYED else 64
            branches = available.get(date)
            if branches is None:
                require(0 < missing.get(date, 0) <= expected, 'Missing support must be signed')
                support.append(dict(setting=group, target=date, accepted=False, expected=expected,
                                    unrecorded=missing[date]))
                continue
            require(date not in missing, 'An accepted month cannot be missing')
            multiplicity = accepted_group(branches, date)
            support.append(dict(setting=group, target=date, accepted=True, expected=expected, unrecorded=0))
            changes, parents, children = [], {}, []
            for row in branches:
                delta, prev, new, mismatch = branch_change(row)
                parent = int(row['parent'])
                require(parents.setdefault(parent, prev) == prev, 'One prior saleable level per parent')
                children.append(new)
                changes.append(delta)
                identity_error = max(identity_error, mismatch)
                stored.append(dict(setting=group, target=date, parent=parent, branch=int(row['branch']),
                                   expanded_multiplicity=multiplicity, parent_zero=abs(prev) <= ZERO_TOL,
                                   child_zero=abs(new) <= ZERO_TOL, **{k: str(v) for k, v in delta.items()}))
            zero['parent'].update(zero_counts(list(parents.values()), multiplicity//2))
            zero['child'].update(zero_counts(children, multiplicity))
            avg = mean(changes)
            date_records.append(avg)
            by_date[date].append(avg)
        groups[group] = dict(complete_months=len(date_records),
                             months_mean_declined={k: sum(direction(row[k]) == 'down' for row in date_records)
                                                   for k in STOCKS})
    require(set(groups) == {f'i{ix}_{mode}' for ix, mode in SETTINGS}, 'All design results')
    equal_date_means = {date: mean(block) for date, block in by_date.items() if len(block) == len(SETTINGS)}
    complete = main_summary(equal_date_means, DATES)
    return dict(full_22_equal_weight=complete, complete_common_dates=len(equal_date_means),
                per_setting=groups, saleable_zero=zero, max_physical_identity_error=float(identity_error)), support, stored


def run(base, dest, family):
    require(dest.resolve().is_relative_to(base.resolve()) and dest.resolve() != base.resolve(),
            'Separate private output inside the selected study folder')
    sources = {'489': arrival, '495': closure}
    result, support, branches = summarize(sources[family](base))
    private = {'support.csv': support}
    if branches:
        private['branches.csv'] = branches
    max_error = result.pop('max_physical_identity_error')
    aggregate = dict(id=517, version=read(REG)['version'], family=int(family), archives_compared=['A', 'B'], **result)
    finish(private_directory(dest), dict(**aggregate, max_physical_identity_error=max_error,
                                        sha256_lf=fingerprints(FILES)), private)
    return aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--dest', type=Path, required=True)
    parser.add_argument('--family', choices=('489', '495'), required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.base, args.dest, args.family), ensure_ascii=False))


if __name__ == '__main__':
    main()
