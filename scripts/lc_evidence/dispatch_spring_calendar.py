"""#624. Retrospective steel surveys around two fixed January-February windows."""
import argparse
from calendar import monthrange
from collections import Counter
from datetime import datetime
from decimal import Decimal as D
from pathlib import Path

from .record import (ROOT, VERIFY, fingerprints, mapped, months, private_directory,
                     read, require, rows, write_json)

REG = ROOT/'references/lc_evidence_dispatch_spring_calendar_20261227.json'
BOOK = ROOT/'references/lc_evidence_delivery_book_20261226.json'
PLAN = VERIFY/'lc_evidence_live_plan_20261225.json'
STOCK = VERIFY/'lc_evidence_emp_market_20261225.json'
FILES = [REG, BOOK, PLAN, STOCK, Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_spring_calendar.py']
DEST = ROOT/'local/dispatch_20261227/calendar'
FLOWS = ('plan', 'output', 'stock_change', 'net_exit')


def sources(study, version):
    require(version in ('A', 'B'), 'Signed editions only')
    p = rows(study/'实据校核_20261225'/('排产'+version)/'issues.csv',
             read(PLAN)['local_sha256']['issues.csv'])
    i = rows(study/'真实校准_20261225'/('市场'+version)/'monthly.csv',
             read(STOCK)['local_sha256']['monthly.csv'])
    return mapped(p, 'target'), mapped(i, 'month')


def observations(plans, stocks):
    design, book = read(REG), read(BOOK)
    require(design['id'] == 624 and design['years'] == [2025, 2026], 'Fixed spring calendar')
    original = set(months(*book['months'])) - {book['exclude']}
    require(len(original) == 22 and book['exclude'] == '2025-04', 'Original target calendar')
    data, segments = {}, []

    def cell(value, half, stamp, source):
        if not value or not half or not stamp or not source:
            return None
        require(D(value).is_finite() and D(half).is_finite() and D(value) > D(half) > 0,
                'Positive survey measure with display precision')
        datetime.fromisoformat(stamp)
        return dict(tonnes=value, half=half, published=stamp, source=source)

    for year in design['years']:
        dates = months(f'{year-1}-10', f'{year}-04')
        segments.append([dates[i:i+3] for i in (0, 2, 4)])
        for j, d in enumerate(dates):
            s = stocks.get(d, {})
            item = data[d] = dict(stock=cell(s.get('mysteel'), '0.5', s.get('published'), s.get('stock_url')))
            if not j:
                continue
            p = plans.get(d, {})
            plan = cell(p.get('planned'), p.get('plan_half'), p.get('forecast'), p.get('plan_source'))
            output = cell(p.get('reported'), p.get('actual_half'), p.get('release'), p.get('report_source'))
            if plan and output:
                require(p['direct'] == '1' and plan['published'] < output['published']
                        and plan['published'][:7] <= d, 'Consecutive monthly survey bulletins')
            prior = data[dates[j-1]].get('output')
            if prior and plan:
                require(plan['source'] == prior['source'] and plan['published'] == prior['published']
                        and D(p['prior']) == D(prior['tonnes']) and D(p['prior_half']) == D(prior['half']),
                        'Same prior production issue')
            item.update(plan=plan, output=output, flags=p.get('flags'), original_target=d in original,
                        plan_before_month=plan['published'][:7] < d if plan else None)
    return data, segments


def forms(dates, version):
    start, mid, end = dates
    plan, output = [Counter({(d, k): 1 for d in (mid, end)}) for k in ('plan', 'output')]
    opening, closing = Counter({(start, 'stock'): 1}), Counter({(end, 'stock'): 1})
    # Counter subtraction drops negative entries. Keep signed coefficients explicitly.
    change, net = Counter(), Counter()
    if version == 'A':
        for a, b in ((start, mid), (mid, end)):
            change[b, 'stock'] += 1
            change[a, 'stock'] -= 1
            net[b, 'output'] += 1
            net[a, 'stock'] += 1
            net[b, 'stock'] -= 1
    else:
        require(version == 'B', 'Endpoint reconstruction')
        change.update(closing)
        change.subtract(opening)
        net.update(output)
        net.subtract(change)
    return dict(opening=opening, closing=closing, plan=plan, output=output,
                stock_change=change, net_exit=net)


def measure(data, weights, divisor=1):
    center = radius = D(0)
    for (d, key), weight in weights.items():
        if weight:
            x = data[d][key]
            if x is None:
                return None
            center += weight*D(x['tonnes'])
            radius += abs(weight)*D(x['half'])
    direction = 'up' if center > radius else 'down' if center < -radius else 'unresolved'
    return dict(value=str(center/divisor), half=str(radius/divisor), direction=direction)


def contrast(data, before, after, days_before, days_after):
    out = {}
    for metric in FLOWS:
        out[metric] = {}
        for key, a, b in (('total', 1, 1), ('daily', days_before, days_after)):
            # Later/b - earlier/a. Repeated inventory endpoints share a single error.
            weights = Counter({k: a*v for k, v in after[metric].items()})
            weights.subtract({k: b*v for k, v in before[metric].items()})
            out[metric][key] = measure(data, weights, a*b)
    return out


def evaluate(plans, stocks, version):
    data, segments = observations(plans, stocks)
    windows, comparisons = [], []
    for group in segments:
        previous = None
        for dates in group:
            start, mid, end = dates
            days = sum(monthrange(*map(int, d.split('-')))[1] for d in (mid, end))
            current = forms(dates, version)
            stamps = [data[d]['plan'] for d in (mid, end)]
            windows.append(dict(months=[mid, end], opening_month=start, days=days,
                                plans_both_published=max(s['published'] for s in stamps) if all(stamps) else None,
                                tonnes={k:measure(data, w) for k, w in current.items()},
                                tonnes_per_day={k:measure(data, current[k], days) for k in FLOWS}))
            if previous is not None:
                changes = contrast(data, previous, current, windows[-2]['days'], days)
                comparisons.append(dict(earlier=windows[-2]['months'], later=[mid, end], changes=changes))
            previous = current
    return dict(cells=data, windows=windows, comparisons=comparisons)


def summary(result):
    cells = list(result['cells'].values())
    targets = [z for z in cells if 'plan' in z]
    pairs = result['comparisons']
    counts = dict(targets=len(targets), original_targets=sum(x['original_target'] for x in targets),
                  plans=sum(x['plan'] is not None for x in targets),
                  actuals=sum(x['output'] is not None for x in targets),
                  stock_slots=len(cells), stock_observed=sum(x['stock'] is not None for x in cells),
                  plan_before_month=sum(x['plan_before_month'] is True for x in targets),
                  flagged=sum(bool(x['flags']) for x in targets),
                  expansion=sum('expanded' in (x['flags'] or '').split('|') for x in targets),
                  windows=len(result['windows']), adjacent_comparisons=len(pairs))
    directions, relative = {}, {}
    reverse = {'up':'down', 'down':'up', 'unresolved':'unresolved', 'missing':'missing'}
    def tally(items):
        return {v:items.count(v) for v in reverse}

    def facing_spring(items):
        return tally([reverse[x] if i % 2 else x for i,x in enumerate(items)])

    for k in FLOWS:
        values = [c['changes'][k] for c in pairs]
        def labels(scale):
            return [r[scale]['direction'] if r[scale] else 'missing' for r in values]
        total, daily = labels('total'), labels('daily')
        directions[k] = dict(total=tally(total), daily=tally(daily),
                             strict_reversals=sum({a,b} == {'up','down'} for a,b in zip(total,daily)))
        relative[k] = dict(total=facing_spring(total), daily=facing_spring(daily))
    return dict(id=624, coverage=counts, adjacent_directions=directions,
                january_february_minus_neighbors=relative)


def run(study, verify=False):
    results = {v:evaluate(*sources(study, v), v) for v in ('A', 'B')}
    require(results['A'] == results['B'], 'Signed editions or arithmetic disagree')
    public = summary(results['A'])
    packet = dict(sha256_lf=fingerprints(FILES), public=public, editions=results)
    if not verify:
        write_json(private_directory(DEST)/'calendar.json', packet)
    require(read(DEST/'calendar.json') == packet, 'Private calendar replay mismatch')
    return public


if __name__ == '__main__':
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    print(json.dumps(run(args.study, args.verify), allow_nan=False))
