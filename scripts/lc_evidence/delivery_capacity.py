"""#508. Separate two directly read capacity layers from relative utilization."""

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

from .record import ROOT, VERIFY, check_hashes, fingerprints, mapped, months, read, require, rows, write_json


REG = ROOT / 'references/lc_evidence_delivery_capacity_20261226.json'
OUT = VERIFY / REG.name
STACK = VERIFY / 'lc_evidence_sc_denominator_20261225.json'
ROUTES = VERIFY / 'lc_evidence_emp_routes_20261225.json'
FILES = [REG, STACK, ROUTES, Path(__file__).resolve()]
PLAN = read(REG)
AXIS_MAX = 180_000
ENDPOINT_TOLERANCE = Fraction(1, 1_000_000)
METHODS = ('shared_axis', 'rectangle')
COMPONENTS = ('capacity', 'load', 'output', 'reported_rate')
DIRECTIONS = ('rise', 'fall', 'undetermined')


def ratio(numerator, denominator):
    require(min(*numerator, *denominator) > 0, 'Positive ratio operands')
    return numerator[0] / denominator[1], numerator[1] / denominator[0]


def intersects(intervals):
    return max(x[0] for x in intervals) <= min(x[1] for x in intervals)


def axis_error(bars):
    """Recover 2e·180000/H from each of the signed #292 bounds."""
    recovered = []
    for row in bars.values():
        for route in ('sc', 'mica'):
            center, low, high = (Fraction(row[route + suffix]) for suffix in ('', '_low', '_high'))
            recovered.extend(((center-low) / (1+low/AXIS_MAX), (high-center) / (1+high/AXIS_MAX)))
    require(min(recovered) > 0 and max(recovered)-min(recovered) <= ENDPOINT_TOLERANCE,
            'The named layers must share one axis error scale')
    return max(recovered)


def monthly(bar, survey, width):
    def rounded(key):
        value = Fraction(survey[key])
        return value - Fraction(1, 2), value + Fraction(1, 2)

    sc, mica = (Fraction(bar[key]) for key in ('sc', 'mica'))
    shared = ratio((sc-width, sc+width), (mica-width, mica+width))
    rect = ratio(tuple(Fraction(bar['sc_'+b]) for b in ('low', 'high')),
                 tuple(Fraction(bar['mica_'+b]) for b in ('low', 'high')))
    require(rect[0] <= shared[0] <= shared[1] <= rect[1], 'Common scale must tighten the box')
    output = ratio(rounded('sc_t'), rounded('mica_t'))
    rate = ratio(rounded('sc_pct'), rounded('mica_pct'))
    return {name: dict(capacity=cap, output=output, load=ratio(output, cap), reported_rate=rate)
            for name, cap in zip(METHODS, (shared, rect), strict=True)}


def changes(old, new):
    return {key: ratio(new[key], old[key]) for key in COMPONENTS}


def direction(change):
    # Comparing a positive ratio to one gives the exact sign of its log.
    return 'rise' if change[0] > 1 else 'fall' if change[1] < 1 else 'undetermined'


def summarize(series, calendar):
    data = [series[month] for month in calendar]
    pairs = [changes(a, b) for a, b in zip(data, data[1:])]
    by_component = {key: Counter(direction(pair[key]) for pair in pairs) for key in COMPONENTS}
    return dict(levels=len(data), changes=len(pairs),
                fixed_relative_capacity=intersects([item['capacity'] for item in data]),
                fixed_relative_load=intersects([item['load'] for item in data]),
                directions={key: {name: by_component[key][name] for name in DIRECTIONS} for key in COMPONENTS},
                both_changes_required=sum(direction(item['capacity']) != 'undetermined' and
                                          direction(item['load']) != 'undetermined' for item in pairs),
                reported_rate_level_compatible=sum(intersects([item['load'], item['reported_rate']]) for item in data),
                reported_rate_change_compatible=sum(intersects([item['load'], item['reported_rate']]) for item in pairs))


def authorized(study, version):
    stack_folder = study / '供给扩张_20261225/同源口径A' / {'A': '核验', 'B': '试算02'}[version]
    route_folder = study / '真实校准_20261225' / ('工艺' + version)
    cap = mapped(rows(stack_folder / 'stack.csv', read(STACK)['local_sha256']['stack.csv']), 'month')
    survey = mapped(rows(route_folder / 'routes.csv', read(ROUTES)['local_sha256']['routes.csv']), 'month')
    all_months = months(*PLAN['windows']['extension'])
    require(sorted(cap) == all_months and set(all_months) <= survey.keys(), 'Complete monthly overlap')
    require(len({x['sha256'] for x in cap.values()}) == 1 and len({x['issue'] for x in cap.values()}) == 1,
            'One stacked capacity chart')
    require(all(survey[month]['report'] == PLAN['main_tonghui_edition']
                for month in months(*PLAN['windows']['main'])), 'One version in main sample')
    width = axis_error(cap)
    paired = {month: monthly(cap[month], survey[month], width) for month in all_months}
    return {method: {key: summarize({month: item[method] for month, item in paired.items()}, months(*bounds))
                     for key, bounds in PLAN['windows'].items()} for method in METHODS}


def verify(receipt):
    check_hashes(receipt, FILES)
    require(receipt['id'] == PLAN['id'] and receipt['version'] == PLAN['version']
            and receipt['archives_compared'] == ['A', 'B'] and receipt['windows'] == PLAN['windows']
            and set(receipt['result']) == set(METHODS), 'Registered scope')
    for windows in receipt['result'].values():
        require(set(windows) == set(PLAN['windows']), 'All windows')
        for key, item in windows.items():
            n = len(months(*PLAN['windows'][key]))
            directions = item['directions']
            require(item['levels'] == n and item['changes'] == n-1 and set(directions) == set(COMPONENTS)
                    and all(set(r) == set(DIRECTIONS) and sum(r.values()) == n-1 for r in directions.values())
                    and 0 <= item['both_changes_required'] <= n-1
                    and 0 <= item['reported_rate_level_compatible'] <= n
                    and 0 <= item['reported_rate_change_compatible'] <= n-1, 'Monthly count identities')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, help='Authorized study folder. Omit to check the public receipt.')
    parser.add_argument('--write-public', action='store_true')
    args = parser.parse_args()
    if args.study:
        a, b = (authorized(args.study, version) for version in ('A', 'B'))
        require(a == b, 'Independent archive reads disagree')
        receipt = verify(dict(id=PLAN['id'], version=PLAN['version'], sha256_lf=fingerprints(FILES),
                              archives_compared=['A', 'B'], windows=PLAN['windows'], result=a))
        if args.write_public:
            write_json(OUT, receipt)
        elif OUT.exists():
            require(receipt == verify(read(OUT)), 'Local replay disagrees with public receipt')
    else:
        require(not args.write_public, 'Writing needs authorized inputs')
        receipt = verify(read(OUT))
    print(json.dumps(receipt['result'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
