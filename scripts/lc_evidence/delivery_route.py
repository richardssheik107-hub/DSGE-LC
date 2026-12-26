"""Section 499: monthly coverage and directions from licensed paired costs."""

import argparse
import json
from collections import Counter
from datetime import date, timedelta
from fractions import Fraction
from pathlib import Path

from . import delivery_clock as clock, delivery_vintage as vintage
from .record import ROOT, VERIFY, check_hashes, fingerprints, mapped, read, require, rows, write_json


REG = ROOT / 'references/lc_evidence_delivery_route_20261226.json'
OUT = VERIFY / REG.name
LATE = VERIFY / 'lc_evidence_emp_late_20261225.json'
HISTORY = VERIFY / 'lc_evidence_emp_routes_20261225.json'
FILES = [REG, LATE, HISTORY, clock.OUT, vintage.OUT, Path(__file__).resolve()]
PROTOCOL = read(REG)
PAIR_FILE = '双工艺同日对照.csv'
BODY = '均为正文'
TIERS = ('baseline', 'current')
OUTCOMES = ('missing_cost', 'missing_output', 'opposite', 'same', 'flat')


def previous_month(first_day):
    return (first_day - timedelta(days=1)).isoformat()[:7]


def direction(previous, current):
    """The sign of a log-ratio change is the sign of its cross-product."""
    require(min(*previous, *current) > 0, 'Positive levels for ratio change')
    change = current[0] * previous[1] - previous[0] * current[1]
    return (change > 0) - (change < 0)


def cost_window(month, pairs):
    cutoff = date.fromisoformat(month + '-01')
    previous = previous_month(cutoff)
    eligible = sorted(day for day, item in pairs.items() if day.isoformat()[:7] == previous
                      and item['body'] and item['available'] < cutoff)
    if len(eligible) < 2 or eligible[-1] - eligible[-2] != timedelta(days=7):
        return None
    older, newer = (pairs[day] for day in eligible[-2:])
    return direction(older['cost'], newer['cost']), older['verified'] and newer['verified']


def paired_costs(table, clocks):
    pairs = {}
    for row in table:
        day = date.fromisoformat(row['统计日'])
        require(day not in pairs, 'Duplicate dual-route date')
        sources = [clocks[row[field]] for field in ('辉石来源', '云母来源')]
        require(all(source['period'] == day.isoformat() and source['topic'] == '分工艺即期成本利润'
                    for source in sources), 'Dual-route source identity')
        available = max(date.fromisoformat(source['safe_day']) for source in sources)
        require(available >= day, 'Disclosure before measurement')
        pairs[day] = dict(cost=tuple(Fraction(row[field]) for field in ('辉石成本', '云母成本')),
                          available=available, body=row['证据'] == BODY,
                          verified=all(source['first_seen_verified'] == '1' for source in sources))
    return pairs


def summarize(pairs, levels, utilization, targets):
    outcomes = Counter()
    eligible, scored, primary_verified, paired_utilization = [], [], [], []
    for month in targets:
        signal = cost_window(month, pairs)
        if signal is None:
            outcomes['missing_cost'] += 1
            continue
        eligible.append(month)
        cost_sign, verified = signal
        if verified:
            primary_verified.append(month)
        prior = previous_month(date.fromisoformat(month + '-01'))
        if {prior, month} <= utilization:
            paired_utilization.append(month)
        if prior not in levels or month not in levels:
            outcomes['missing_output'] += 1
            continue
        scored.append(month)
        output_sign = direction(levels[prior], levels[month])
        product = cost_sign * output_sign
        outcomes['opposite' if product < 0 else 'same' if product > 0 else 'flat'] += 1
    return dict(eligible=eligible, scored=scored, first_seen_verified=primary_verified,
                same_source_output_and_utilization=paired_utilization,
                counts={key: outcomes[key] for key in OUTCOMES})


def authorized(study, version):
    archive = study / clock.ARCHIVE / ('归档' + version)
    vintage.verify(archive)
    clocks = clock.inputs(study, version)
    tables = [mapped(rows(archive / folder / PAIR_FILE), '统计日')
              for folder in ('baseline/08_surveys', '10_surveys')]
    baseline, current = tables
    require(baseline.keys() == current.keys() and all(
        row == dict(current[day], 证据=row['证据']) for day, row in baseline.items()),
        'Evidence-tier comparison must retain the same dates, amounts and sources')
    for row in current.values():
        both_screened = all(clocks[row[name]]['screened'] == '1' for name in ('辉石来源', '云母来源'))
        require(both_screened == (row['证据'] == BODY), 'Current dual-route evidence labels')

    late = study / '真实校准_20261225' / ('工艺延后' + version)
    certified = read(LATE)['local_sha256']
    hc = mapped(rows(late / 'hc_secondary.csv', certified['hc_secondary.csv']), 'month')
    th = mapped(rows(late / 'th_targets.csv', certified['th_targets.csv']), 'month')
    history = late.parent / ('工艺' + version) / 'routes.csv'
    levels = {month: (int(row['sc_t']), int(row['mica_t'])) for month, row in hc.items()}
    full = {row['month'] for row in rows(history, read(HISTORY)['local_sha256']['routes.csv'])}
    full.update(month for month, row in th.items() if row['status'] == 'paired')
    targets = PROTOCOL['targets']
    receipt = {tier: summarize(paired_costs(table.values(), clocks), levels, full, targets)
               for tier, table in zip(TIERS, tables, strict=True)}
    common = [month for month in receipt['baseline']['scored'] if month in receipt['current']['scored']]
    new = [month for month in receipt['current']['scored'] if month not in common]
    return dict(tiers=receipt, added_scored=new, common_scored=common,
                dual_cost_dates=len(current),
                dual_body_dates={tier: sum(row['证据'] == BODY for row in table.values())
                                 for tier, table in zip(TIERS, tables, strict=True)},
                target_output_with_prior=[t for t in targets if t in levels and
                                           previous_month(date.fromisoformat(t + '-01')) in levels],
                output_reported_change_breaks=[t for t in targets if t in hc and
                                               any(hc[t][k] not in ('', '0') for k in ('sc_gap', 'mica_gap'))])


def verify(receipt):
    check_hashes(receipt, FILES)
    require(receipt['version'] == PROTOCOL['version'] and receipt['targets'] == PROTOCOL['targets'],
            'Registered calendar and version')
    require(receipt['archives_compared'] == ['A', 'B'], 'Both authorized copies')
    result = receipt['result']
    for tier in TIERS:
        info = result['tiers'][tier]
        counts = info['counts']
        require(set(counts) == set(OUTCOMES) and all(type(n) is int and n >= 0 for n in counts.values())
                and sum(counts.values()) == len(receipt['targets']), 'All target months accounted for')
        require(len(info['eligible']) == len(receipt['targets']) - counts['missing_cost']
                and len(info['scored']) == sum(counts[k] for k in ('opposite', 'same', 'flat'))
                and len(info['scored']) + counts['missing_output'] == len(info['eligible'])
                and set(info['scored']) <= set(info['eligible']) <= set(receipt['targets'])
                and set(info['first_seen_verified']) <= set(info['eligible'])
                and set(info['same_source_output_and_utilization']) <= set(info['eligible']),
                'Coverage and score conservation')
    original, latest = (set(result['tiers'][tier]['scored']) for tier in TIERS)
    require(result['common_scored'] == sorted(original & latest)
            and result['added_scored'] == sorted(latest - original), 'Upgrade contribution')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, help='Authorized study folder. With no path, verify the public record.')
    parser.add_argument('--write-public', action='store_true', help='Write the aggregate receipt to its registered path.')
    args = parser.parse_args()
    if args.study is None:
        require(not args.write_public, 'Writing requires authorized inputs')
        receipt = verify(read(OUT))
    else:
        a = authorized(args.study, 'A')
        b = authorized(args.study, 'B')
        require(a == b, 'Independent archive reads differ')
        receipt = verify(dict(version=PROTOCOL['version'], targets=PROTOCOL['targets'],
                              archives_compared=['A', 'B'], sha256_lf=fingerprints(FILES), result=a))
        if args.write_public:
            write_json(OUT, receipt)
        elif OUT.exists():
            require(receipt == verify(read(OUT)), 'Aggregate certificate differs')
    print(json.dumps(receipt['result'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
